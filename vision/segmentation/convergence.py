"""Equal-update Oxford-IIIT Pet comparison with a shared stopping window."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from vision.segmentation.distill import partition
from vision.segmentation.model import Pets
from vision.segmentation.refinement import states, uniform_loss
from vision.segmentation.train import load, scores, splits


DEPTH = {"one": 1, "four": 4, "eight": 8}
KINDS = ("cnn", "transformer", *DEPTH, "adaptive")


def build(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    m = Pets()
    if kind != "adaptive":
        m.stop = None
    if kind in ("cnn", "transformer"):
        m.population = None
        m.tasks = None
        m.core = (nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
                  if kind == "cnn" else nn.TransformerEncoderLayer(
                      64, 4, 192, batch_first=True, dropout=0.))
    return m


def baseline(m, kind, x):
    features = m.encoder(x)
    pixels = features.flatten(2).transpose(1, 2)
    h = m.core(features).flatten(2).transpose(1, 2) if kind == "cnn" else m.core(pixels)
    return pixels, m.vote(h).softmax(1).transpose(1, 2) @ h


def loss(m, kind, x, labels):
    if kind == "adaptive":
        return m.loss(x, labels, 8, 0.)
    if kind in DEPTH:
        return uniform_loss(m, x, labels, DEPTH[kind])
    pixels, ctx = baseline(m, kind, x)
    return m.errors(ctx, pixels, labels).mean()


@torch.inference_mode()
def predict(m, kind, x):
    if kind == "adaptive":
        return m.predict(x, 8)[0]
    if kind in DEPTH:
        for pixels, ctx in states(m, x, DEPTH[kind]):
            pass
    else:
        pixels, ctx = baseline(m, kind, x)
    return [m.decode(i, ctx[:, i], pixels) for i in range(3)]


def plateau(history):
    return len(history) > 5 and max(history[-5:]) <= max(history[:-5])+.005


def evaluate(m, kind, data):
    x, *y = data
    batches = [predict(m.eval(), kind, b) for b in x.split(128)]
    return scores([torch.cat(z) for z in zip(*batches)], y)


@torch.inference_mode()
def adaptive_work(m, data):
    x, *y = data
    steps = torch.cat([m.predict(b, 8)[1]["steps"] for b in x.split(128)])
    outputs = [m.predict(b, 1)[0] for b in x.split(128)]
    first = scores([torch.cat(z) for z in zip(*outputs)], y)
    return dict(steps=steps.float().mean(0).tolist(), work=float(steps.amax(1).float().mean()),
                first=first)


def run(seed, train, val, test, folder):
    x, *y = train
    models, opts, history = {}, {}, {}
    for kind in KINDS:
        torch.manual_seed(seed)
        m = models[kind] = build(kind).cuda()
        opts[kind] = torch.optim.AdamW(m.parameters(), lr=.002, fused=True)
        history[kind] = []
    rng = torch.Generator(device=x.device).manual_seed(seed)
    for epoch in range(1, 41):
        lr = .0002 + .0009*(1+math.cos(math.pi*min(epoch-1, 23)/23))
        batches = torch.randperm(len(x), generator=rng, device=x.device).split(128)
        for kind, m in models.items():
            m.train()
            opt = opts[kind]
            opt.param_groups[0]["lr"] = lr
            for ids in batches:
                opt.zero_grad()
                error = loss(m, kind, x[ids], [t[ids] for t in y])
                error.backward()
                opt.step()
            if not torch.isfinite(error):
                raise RuntimeError("nonfinite objective")
            metrics = evaluate(m, kind, val)
            history[kind].append(metrics[2])
            print(json.dumps(dict(seed=seed, epoch=epoch, kind=kind, val=metrics)), flush=True)
        if epoch >= 24 and all(map(plateau, history.values())):
            break
    for kind, m in models.items():
        metrics = evaluate(m, kind, test)
        stats = adaptive_work(m, test) if kind == "adaptive" else {}
        with (folder / f"{kind}-{seed}.pt").open("xb") as file:
            torch.save(m.state_dict(), file)
        print(json.dumps(dict(seed=seed, kind=kind, epoch=epoch, updates=epoch*len(batches),
                              params=sum(p.numel() for p in m.parameters()), test=metrics,
                              plateau=plateau(history[kind]), **stats)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.35)
    trainval, test = splits(args.root)
    train, val = partition(trainval)
    data = [load(args.root, rows) for rows in (train, val, test)]
    for seed in (17, 29, 41):
        run(seed, *data, args.folder)
