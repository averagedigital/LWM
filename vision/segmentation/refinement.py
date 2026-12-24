"""Train all workspace rounds on the same labels with uniform weight."""
import argparse
from pathlib import Path

import torch

from vision.segmentation.train import fit, load, splits


def states(model, x, rounds):
    pixels, h, valid = model.start(x, rounds)
    pending = x.new_ones(len(x), 3)
    for t in range(rounds):
        h, ctx = model.advance(pixels, h, valid, pending)
        yield pixels, ctx
        if t+1 < rounds and not model.fixed:
            h, valid, _, _ = model.population(h, valid)


def uniform_loss(model, x, targets, rounds):
    return torch.stack([model.errors(ctx, pixels, targets)
                        for pixels, ctx in states(model, x, rounds)]).mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.30)
    x, *y = load(args.root, splits(args.root)[0])
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        model = fit(x, y, False, uniform_loss)
        with (args.folder / f"uniform{seed}.pt").open("xb") as file:
            torch.save(model.state_dict(), file)
        print(f"seed={seed}", flush=True)
