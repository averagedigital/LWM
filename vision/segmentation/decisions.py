"""Independent next-step value and best-so-far selection on frozen contexts."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vision.segmentation.depth import compare
from vision.segmentation.model import Pets
from vision.segmentation.refinement import states
from vision.segmentation.train import load, splits


class Scores(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
                                   for _ in range(3))

    def forward(self, ctx):
        return torch.cat([head(ctx[..., i, :]) for i, head in enumerate(self.heads)], -1)


def gains(errors):
    return errors[:, :-1]-errors[:, 1:]


def learn(model, x, targets, rounds=8, epochs=20):
    if model.training or rounds < 2 or epochs < 1:
        raise ValueError("eval model, at least two rounds and positive epochs required")
    contexts, errors = [], []
    with torch.no_grad():
        for ids in torch.arange(len(x), device=x.device).split(128):
            y = [t[ids] for t in targets]
            history = list(states(model, x[ids], rounds))
            contexts.append(torch.stack([c for _, c in history], 1))
            errors.append(torch.stack([model.errors(c, p, y) for p, c in history], 1))
    ctx, err = torch.cat(contexts), torch.cat(errors)
    delta = gains(err)
    scale = delta.square().mean((0, 1)).sqrt().clamp_min(1e-8)
    value, selector = Scores().to(x.device), Scores().to(x.device)
    opt = torch.optim.AdamW([*value.parameters(), *selector.parameters()], lr=.002)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), device=x.device).split(128):
            opt.zero_grad()
            v = F.mse_loss(value(ctx[ids, :-1]), delta[ids]/scale)
            weights = selector(ctx[ids]).softmax(1)
            choice = (weights*err[ids]).sum(1).mean()
            loss = v + choice
            loss.backward()
            opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite decision loss")
    return value.eval(), selector.eval()


@torch.inference_mode()
def decide(model, x, rounds, head, mode):
    if model.training or mode not in ("value", "selector"):
        raise ValueError("eval model and known policy required")
    out, chosen, _ = route(model, x, rounds, **{mode: head})
    return out, chosen


@torch.inference_mode()
def route(model, x, rounds, *, value=None, selector=None):
    if model.training or (value is None and selector is None):
        raise ValueError("eval model and at least one decision head required")
    pixels, h, valid = model.start(x, rounds)
    ids = torch.arange(len(x), device=x.device)
    selected = pixels.new_zeros(len(x), 3, pixels.size(-1))
    best = pixels.new_full((len(x), 3), -torch.inf)
    steps = ids.new_zeros(len(x), 3)
    stopped = torch.zeros_like(steps)
    for t in range(1, rounds+1):
        # Match the all-pending trajectory used to train the frozen core.
        h, ctx = model.advance(pixels[ids], h, valid, x.new_ones(len(ids), 3))
        pending = stopped[ids] == 0
        finish = pending if t == rounds else torch.zeros_like(pending)
        if value is not None and t < rounds:
            finish = pending & (value(ctx) <= 0)
        stopped[ids] = torch.where(finish, t, stopped[ids])
        if selector is None:
            take = finish
        else:
            scores = selector(ctx)
            take = pending & (scores > best[ids])
            best[ids] = torch.maximum(best[ids], scores)
        selected[ids] = torch.where(take[..., None], ctx, selected[ids])
        steps[ids] = torch.where(take, t, steps[ids])
        if t == rounds:
            break
        if value is not None:
            live = (stopped[ids] == 0).any(1)
            ids, h, valid = ids[live], h[live], valid[live]
            if not len(ids):
                break
        if not model.fixed:
            h, valid, _, _ = model.population(h, valid)
    return [model.decode(i, selected[:, i], pixels) for i in range(3)], steps, stopped


def run(root, folder):
    train, test = splits(root)
    x, *y = load(root, train)
    images, *labels = load(root, test)
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        model = Pets().cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(folder / f"uniform{seed}.pt", weights_only=True, map_location="cpu"))
        value, selector = learn(model, x, y)
        with (folder / f"heads{seed}.pt").open("xb") as file:
            torch.save(dict(value=value.state_dict(), selector=selector.state_dict()), file)
        for name, head, mode, budget in (("first", value, "value", 1),
                                         ("value", value, "value", 8),
                                         ("selector", selector, "selector", 8)):
            preds, indices = zip(*(decide(model, b, budget, head, mode) for b in images.split(128)))
            out = [torch.cat(z) for z in zip(*preds)]
            steps = torch.cat(indices)
            if name == "first":
                first = out
            work = float(steps.amax(1).float().mean()) if mode == "value" else budget
            print(json.dumps(dict(seed=seed, mode=name, work=work, chosen=steps.float().mean(0).tolist(),
                                  **compare(first, out, labels))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    run(args.root, args.folder)
