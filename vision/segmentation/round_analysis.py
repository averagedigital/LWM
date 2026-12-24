"""Measure depth scaling, hidden states and causal exits on frozen trajectories."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from vision.segmentation.budget import best_depth
from vision.segmentation.decisions import Scores, gains
from vision.segmentation.distill import partition
from vision.segmentation.rounds import MODES, STUDY, EPOCHS, Recurrent
from vision.segmentation.train import load, scores, splits


def geometry(h, valid):
    h = h.masked_fill(~valid[..., None], 0.)
    s = torch.linalg.svdvals(h)
    p = s / s.sum(1, keepdim=True).clamp_min(1e-12)
    rank = (-(p*p.clamp_min(1e-12).log()).sum(1)).exp()
    n = valid.sum(1)
    unit = F.normalize(h, dim=-1)
    total = unit.sum(1).square().sum(1) - unit.square().sum((1, 2))
    cosine = total / (n*(n-1)).clamp_min(1)
    return rank, cosine


def exits(stop, quality=None):
    """Zero-based first stop, optionally selecting the best context in its prefix."""
    t = torch.arange(stop.shape[1], device=stop.device)[None, :, None]
    last = torch.where(stop, t, stop.shape[1]-1).amin(1)
    if quality is None:
        return last
    return quality.masked_fill(t > last[:, None], -torch.inf).argmax(1)


def risk(logits, errors):
    halt = logits[:, :-1].sigmoid()
    survival = torch.cat((torch.ones_like(errors[:, :1]), 1-halt), 1).cumprod(1)
    return (survival*torch.cat((halt, torch.ones_like(errors[:, :1])), 1)*errors).sum(1).mean()


def fit_heads(model, data, epochs=20):
    x, *y = data
    if model.training or epochs < 1:
        raise ValueError("frozen eval backbone and positive epochs required")
    contexts, errors = [], []
    with torch.no_grad():
        for ids in torch.arange(len(x), device=x.device).split(128):
            history = list(model.trace(x[ids], 8))
            labels = [v[ids] for v in y]
            contexts.append(torch.stack([s.context for s in history], 1))
            errors.append(torch.stack([model.errors(s.context, s.pixels, labels) for s in history], 1))
    ctx, err = torch.cat(contexts, 0), torch.cat(errors, 0)
    delta = gains(err)
    scale = delta.square().mean((0, 1)).sqrt().clamp_min(1e-8)
    heads = torch.nn.ModuleDict({k: Scores() for k in ("stop", "value", "selector")}).to(x.device)
    opt = torch.optim.AdamW(heads.parameters(), lr=.002)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), device=x.device).split(128):
            opt.zero_grad()
            c = ctx[ids]
            loss = risk(heads["stop"](c), err[ids])
            loss = loss + F.mse_loss(heads["value"](c[:, :-1]), delta[ids]/scale)
            loss = loss + (heads["selector"](c).softmax(1)*err[ids]).sum(1).mean()
            loss.backward()
            opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite head loss")
    return heads.eval()


def quality(out, y):
    p, g = (out[2] > 0) & (y[2] >= 0), y[2] == 1
    iou = (p & g).sum((1, 2))/(p | g).sum((1, 2)).clamp_min(1)
    return torch.stack((out[0].argmax(1) == y[0], out[1].argmax(1) == y[1], iou), 1)


def compare(first, last, y):
    a, b = quality(first, y), quality(last, y)
    return dict(better=(b > a).sum(0).tolist(), worse=(b < a).sum(0).tolist())


def diagnostics(m, data):
    x, *y = data
    # Fixed validation probe, gradient of the terminal objective, no optimizer step.
    m.zero_grad(set_to_none=True)
    history = list(m.trace(x[:128], 8))
    for step in history:
        step.state.retain_grad()
    end = history[-1]
    m.errors(end.context, end.pixels, [t[:128] for t in y]).mean().backward()
    rows = []
    with torch.no_grad():
        for s in history:
            rank, cos = geometry(s.state, s.valid)
            valid = s.valid
            paired = valid.sum(1) > 1
            rows.append(dict(rank=rank.mean().item(),
                             cosine=cos[paired].mean().item() if paired.any() else None,
                             pairs=int(paired.sum()), live=valid.sum(1).float().mean().item(),
                             active=s.active[valid].mean().item(),
                             delta=(s.state-s.before)[valid].norm(dim=1).mean().item(),
                             grad=s.state.grad[valid].norm(dim=1).mean().item(),
                             births=int(s.births.sum()), merges=int(s.merges.sum())))
    m.zero_grad(set_to_none=True)
    return rows


@torch.inference_mode()
def evaluate(m, data, heads, depths=None):
    x, *y = data
    # Replay causal decisions on a shared eight-round trace. No timing claims.
    histories, outputs = [], []
    for b in x.split(128):
        history = list(m.trace(b, 8))
        histories.append(torch.stack([s.context for s in history], 1))
        outputs.append([torch.stack([m.decode(i, s.context[:, i], s.pixels)
                                     for s in history], 1) for i in range(3)])
    ctx = torch.cat(histories)
    logits = [torch.cat(a) for a in zip(*outputs)]
    if not all(torch.isfinite(z).all() for z in logits):
        raise RuntimeError("nonfinite predictions")
    rounds = [[a[:, t] for a in logits] for t in range(8)]
    prefix = [scores(z, y) for z in rounds]
    if depths is None:
        depths = best_depth(prefix)
    fixed = [prefix[t-1][i] for i, t in enumerate(depths)]
    budgets = []
    for t in (1, 2, 4):
        if m.condition is None:
            budgets.append(prefix[t-1])
        else:
            batches = [m.predict(b, t)[0] for b in x.split(128)]
            budgets.append(scores([torch.cat(a) for a in zip(*batches)], y))
    budgets.append(prefix[-1])
    oracle = torch.stack([quality(z, y) for z in rounds]).amax(0)
    report = dict(prefix=prefix, depths=depths, fixed=fixed, budgets=budgets,
                  changes=[compare(rounds[0], z, y) for z in rounds],
                  oracle_gap=(oracle-quality(rounds[0], y)).mean(0).tolist())
    value = heads["value"](ctx) <= 0
    rank = heads["selector"](ctx)
    rows = torch.arange(len(x), device=x.device)
    for name, stop, ranking in (("stop", heads["stop"](ctx) > 0, None),
                                ("value", value, None),
                                ("selector", torch.zeros_like(value), rank),
                                ("combined", value, rank)):
        ids = exits(stop, ranking)
        selected = [z[rows, ids[:, i]] for i, z in enumerate(logits)]
        report[name] = dict(scores=scores(selected, y), steps=(ids.float()+1).mean(0).tolist(),
                            gap=(oracle-quality(selected, y)).mean(0).tolist(),
                            forced=(~stop.any(1)).float().mean(0).tolist())
    return report


def run(root, folder, output, modes=MODES):
    output.mkdir(exist_ok=False)
    trainval, test = splits(root)
    train, val = partition(trainval)
    training, validation, held = [load(root, rows) for rows in (train, val, test)]
    ids = torch.randperm(len(val), generator=torch.Generator().manual_seed(113))[:128]
    probe = [v[ids] for v in validation]
    for seed in EPOCHS:
        for mode in modes:
            name = f"{mode}-{seed}.pt"
            m = Recurrent(mode).cuda()
            m.load_state_dict(torch.load(folder/name, weights_only=True, map_location="cpu"))
            m.eval()
            torch.manual_seed(seed)
            heads = fit_heads(m, training)
            with (output/name).open("xb") as file:
                torch.save(heads.state_dict(), file)
            metrics = evaluate(m, validation, heads)
            final = evaluate(m, held, heads, metrics["depths"])
            print(json.dumps(dict(mode=mode, seed=seed, validation=metrics, test=final,
                                  probe=diagnostics(m, probe)), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--population", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.4)
    run(args.root, args.folder, args.output, STUDY if args.population else MODES)
