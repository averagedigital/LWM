"""Paired one-round fine-tuning with and without latent depth distillation."""
import argparse
import random
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from vision.segmentation.decisions import learn
from vision.segmentation.refinement import states, uniform_loss
from vision.segmentation.train import fit, load, splits


def partition(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row[2]].append(row)
    rng = random.Random(113)
    train, val = [], []
    for group in groups.values():
        rng.shuffle(group)
        n = round(len(group)/5)
        val.extend(group[:n])
        train.extend(group[n:])
    return train, val


@torch.no_grad()
def teacher_targets(contexts, errors):
    # First index wins ties, so a teacher must strictly improve on round one.
    best = errors.argmin(1)
    rows = torch.arange(len(best), device=best.device)[:, None]
    tasks = torch.arange(best.size(1), device=best.device)
    return contexts[rows, best, tasks], best > 0


@torch.no_grad()
def extract(model, x, labels):
    targets, masks = [], []
    for ids in torch.arange(len(x), device=x.device).split(128):
        y = [t[ids] for t in labels]
        history = list(states(model, x[ids], 8))
        ctx = torch.stack([c for _, c in history], 1)
        error = torch.stack([model.errors(c, p, y) for p, c in history], 1)
        target, mask = teacher_targets(ctx, error)
        targets.append(target)
        masks.append(mask)
    return torch.cat(targets), torch.cat(masks)


def fine_tune(base, x, labels, batches, teacher=None):
    student = deepcopy(base).train().requires_grad_(True)
    opt = torch.optim.AdamW(student.parameters(), lr=.0002)
    for ids in batches:
        opt.zero_grad()
        pixels, ctx = next(states(student, x[ids], 1))
        loss = student.errors(ctx, pixels, [t[ids] for t in labels]).mean()
        if teacher is not None:
            targets, mask = teacher
            loss = loss + ((ctx-targets[ids]).square().mean(-1)*mask[ids]).mean()
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite fine-tuning loss")
    return student.eval()


def run(root, folder):
    train, val = partition(splits(root)[0])
    print(f"train={len(train)} validation={len(val)}", flush=True)
    x, *y = load(root, train)
    folder.mkdir(exist_ok=False)
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        base = fit(x, y, False, uniform_loss).eval().requires_grad_(False)
        value, selector = learn(base, x, y)
        teacher = extract(base, x, y)
        batches = [ids for _ in range(2) for ids in torch.randperm(len(x), device=x.device).split(128)]
        control = fine_tune(base, x, y, batches)
        student = fine_tune(base, x, y, batches, teacher)
        print(f"seed={seed} improved={teacher[1].float().mean(0).tolist()}", flush=True)
        with (folder / f"paired{seed}.pt").open("xb") as file:
            torch.save(dict(base=base.state_dict(), value=value.state_dict(), selector=selector.state_dict(),
                            control=control.state_dict(), student=student.state_dict(),
                            validation=[r[0] for r in val]), file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    run(args.root, args.folder)
