"""Paired all-head probes under equal dense matrix shapes."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from vision.segmentation.model import Pets
from vision.segmentation.train import load, scores, splits


def trace(model, x, rounds, *, soft=False):
    if model.training:
        raise ValueError("eval mode required")
    pixels, h, valid = model.start(x, rounds)
    survival = x.new_ones(len(x), 3)
    for step in range(rounds):
        extra = model.population.capacity - h.size(1)
        h = F.pad(h, (0, 0, 0, extra))
        valid = F.pad(valid, (0, extra))
        h, ctx = model.advance(pixels, h, valid, survival, dense=True)
        out = [model.decode(i, ctx[:, i], pixels) for i in range(3)]
        yield dict(out=out, dense=h.size(1), width=valid.float().mean(0).sum(), survival=survival)
        if step+1 == rounds:
            break
        if soft:
            halt = torch.cat([stop(ctx[:, i]) for i, stop in enumerate(model.stop)], 1)
            survival = survival*(1-halt.sigmoid())
        # Both controls pay for the same proposals. Fixed memory discards them.
        proposed, mask, _, _ = model.population(h, valid)
        if not model.fixed:
            h, valid = proposed, mask


def quality(out, targets):
    correct = [(z.argmax(1) == y).float() for z, y in zip(out[:2], targets[:2])]
    pred = (out[2] > 0) & (targets[2] >= 0)
    truth = targets[2] == 1
    union = (pred | truth).sum((1, 2))
    iou = (pred & truth).sum((1, 2))/union.clamp_min(1)
    return torch.stack([*correct, iou], 1)


def compare(first, now, targets):
    diff = quality(now, targets)-quality(first, targets)
    return dict(scores=scores(now, targets), fixed=(diff > 0).sum(0).tolist(),
                broken=(diff < 0).sum(0).tolist())


@torch.inference_mode()
def evaluate(model, x, targets, rounds=8):
    batches = x.split(128)
    forced = [list(trace(model, batch, rounds)) for batch in batches]
    reach = torch.stack([torch.stack([r["survival"].sum(0) for r in trace(model, batch, rounds, soft=True)])
                         for batch in batches]).sum(0)/len(x)
    for i, rows in enumerate(zip(*forced)):
        out = [torch.cat(parts) for parts in zip(*(row["out"] for row in rows))]
        if i == 0:
            first = out
        width = sum(r["width"]*len(b) for r, b in zip(rows, batches))/len(x)
        yield dict(step=i+1, width=float(width), dense=rows[0]["dense"],
                   reach=reach[i].tolist(), **compare(first, out, targets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    x, *y = load(args.root, splits(args.root)[1])
    model = Pets(fixed=args.fixed).cuda().eval()
    for path in args.weights:
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        for row in evaluate(model, x, y):
            print(json.dumps(dict(model=path.stem, fixed_memory=args.fixed, **row)), flush=True)
