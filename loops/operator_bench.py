"""Paired CUDA experiments for delayed arguments and operator transfer."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from loops.graph_observe import adapter, symbols
from loops.operator_workspace import KINDS, Workspace, programs, execute
from loops.reasoning import SEEDS


def score(pred, target):
    delta = (pred-target).abs()
    hit = delta.amax(-1) <= .1
    return dict(accuracy=float(hit.float().mean()), all32=float(hit.all(1).float().mean()),
                rmse=float(delta.square().mean().sqrt()))


def intervention(pred, original, donor):
    changed = (original-donor).abs().amax(-1) > .2
    if not changed.any():
        return None
    return score(pred[changed][:, None], donor[changed][:, None])["accuracy"]


def batch(depth, seed, held=False, n=128, count=8):
    ids = programs(n, depth, seed, held)
    x = 2*torch.rand(n, count, 4, generator=torch.Generator().manual_seed(seed+10000000))-1
    return ids.cuda(), x.cuda(), execute(ids, x).cuda()


def consistency(model, ids, x):
    cut = ids.size(1)//2
    a, b = model.prepare(ids[:, :cut]), model.prepare(ids[:, cut:])
    composed = model.answer(model.compose(a, b), x)
    return F.mse_loss(composed, model.answer(b, model.answer(a, x)))


def fit(model, data, regularize):
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=0.)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(data))
    for ids, x, y in data:
        pred = model.answer(model.prepare(ids), x)
        loss = F.mse_loss(pred, y)
        if regularize and ids.size(1) > 1:
            loss = loss + consistency(model, ids, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")


def replay(model, ids, x):
    for primitive in ids.split(1, 1):
        x = model.answer(model.prepare(primitive), x)
    return x


def timing(call):
    times = []
    for i in range(24):
        torch.cuda.synchronize()
        start = perf_counter()
        call()
        torch.cuda.synchronize()
        if i >= 4:
            times.append((perf_counter()-start)*1000)
    return median(times)


@torch.no_grad()
def evaluate(model, data):
    ids, x, y = data
    slot = model.prepare(ids)
    pred = model.answer(slot, x)
    result = score(pred, y)
    donor = execute(ids.roll(1, 0), x)
    result["donor"] = intervention(model.answer(slot.roll(1, 0), x), y, donor)
    result["unchanged_slot"] = intervention(pred, y, donor)
    if model.kind in ("operator", "matrix"):
        cut = ids.size(1)//2
        a, b = model.prepare(ids[:, :cut]), model.prepare(ids[:, cut:])
        composed = model.answer(model.compose(a, b), x)
        sequential = model.answer(b, model.answer(a, x))
        result["primitive_replay"] = score(replay(model, ids, x), y)
        result["sequential"] = score(sequential, y)
        result["consistency"] = score(composed, sequential)
        result["reverse"] = score(model.answer(model.compose(b, a), x), y)
    if ids.size(1) in (8, 64):
        result["bytes"] = slot.numel()*slot.element_size()//len(ids)
        result["prepare_ms"] = timing(lambda: model.prepare(ids))
        result["apply_ms"] = timing(lambda: model.answer(slot, x))
        result["total_ms"] = timing(lambda: model.answer(model.prepare(ids), x))
        result["serial_ms"] = timing(lambda: serial(model, ids, x))
    return result


def serial(model, ids, x):
    slot = model.prepare(ids)
    return [model.answer(slot, arg) for arg in x.split(1, 1)]


def modalities(data, seed):
    a, labels, splits = data["audio"]
    def audio(indices):
        idx = torch.tensor(indices, device=a.device)
        idx = idx[labels[idx] < 7]
        return a[idx], labels[idx]
    sound = adapter(*(audio(ids) for ids in splits[seed]), seed)
    image = adapter(*((data[k][0].float()/255, data[k][1]) for k in ("train", "t10k")), seed)
    digits = torch.randint(7, (512, 32, 4), generator=torch.Generator().manual_seed(683)).cuda()
    views = {"clean": digits}
    for name, (pred, truth, _) in (("image", image), ("sound", sound)):
        views[name] = symbols(pred, truth, F.one_hot(digits, 7), 725).argmax(-1)
    views["mixed"] = torch.cat((views["image"][..., :2], views["sound"][..., 2:]), -1)
    return {k: (v.float()-3)/3 for k,v in views.items()}


def run(inputs, output, regularize):
    output.mkdir(parents=True)
    data = torch.load(inputs, map_location="cuda", weights_only=True)
    tests = {str(d): batch(d, 80100+d, True, 512, 32) for d in (2, 8, 16, 32, 64)}
    tests["seen8"] = batch(8, 80201, False, 512, 32)
    for seed in SEEDS:
        train = [batch(i%8+1, seed*10000+i) for i in range(1600)]
        views = modalities(data, seed)
        ids = tests["8"][0]
        target = execute(ids, views["clean"])
        for kind in (("operator",) if regularize else KINDS):
            torch.manual_seed(seed)
            m = Workspace(kind).cuda()
            start = perf_counter()
            fit(m, train, regularize)
            stats = dict(regularize=regularize, seconds=perf_counter()-start, params=sum(p.numel() for p in m.parameters()))
            m.eval().requires_grad_(False)
            stats["tests"] = {k: evaluate(m, v) for k,v in tests.items()}
            slot = m.prepare(ids)
            stats["views"] = {k: score(m.answer(slot, v), target) for k,v in views.items()}
            tag = f"{seed}-{kind}"
            (output/f"{tag}.json").write_text(json.dumps(stats, allow_nan=False))
            torch.save(m.state_dict(), output/f"{tag}.pt")
            print(tag, [round(v["accuracy"], 4) for v in stats["tests"].values()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--regularize", action="store_true")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
