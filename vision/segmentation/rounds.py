"""Train a single shared transition at fixed or sampled terminal depths."""
import argparse
import json
import math
from pathlib import Path
import random
from typing import NamedTuple

import torch
from torch import nn

from vision.segmentation.distill import partition
from vision.segmentation.model import Pets
from vision.segmentation.train import load, splits


MODES = ("one", "eight", "mixed", "conditioned", "staged", "residual", "fixed")
STUDY = ("fixed", "split", "merge", "staged", "decorrelate", "votes")
EPOCHS = {17: 30, 29: 26, 41: 29}


def budget(mode, epoch, epochs, draw):
    if mode == "eight":
        return 8
    if mode == "one" or (mode in (*STUDY, "residual") and epoch < epochs//2):
        return 1
    return draw


class Step(NamedTuple):
    pixels: torch.Tensor
    context: torch.Tensor
    before: torch.Tensor
    state: torch.Tensor
    valid: torch.Tensor
    active: torch.Tensor
    births: torch.Tensor
    merges: torch.Tensor


class Recurrent(Pets):
    def __init__(self, mode):
        if mode not in MODES + STUDY:
            raise ValueError(mode)
        super().__init__(fixed=mode == "fixed")
        self.mode = mode
        if mode in ("split", "merge"):
            self.population.actions = mode
        self.stop.requires_grad_(False)
        self.condition = None
        if mode in ("conditioned", "residual", *STUDY):
            self.condition = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 64))
        self.retain = nn.Linear(128, 64) if mode == "residual" else None

    def trace(self, x, rounds):
        if not 1 <= rounds <= 8:
            raise ValueError("budget must be in [1, 8]")
        pixels, h, valid = self.start(x, rounds)
        # Hold all tasks open so later exit policies see the training trajectory.
        evidence = pixels + self.tasks.sum(0)
        if self.condition is not None:
            t = torch.arange(1, rounds+1, device=x.device, dtype=x.dtype)
            shifts = self.condition(torch.stack((t/8, t/rounds, t.new_full(t.shape, rounds/8)), 1))
        births = merges = valid.new_zeros(len(x), dtype=torch.long)
        for i in range(rounds):
            inputs = evidence if self.condition is None else evidence + shifts[i]
            before = h
            h, active, _ = self.core.advance(inputs, h, False, valid)
            if self.retain is not None:
                keep = self.retain(torch.cat((before, h), -1)).sigmoid()
                h = h + keep*(before-h)
            vote = self.vote(h).masked_fill(~valid[..., None], -torch.inf).softmax(1)
            context = vote.transpose(1, 2) @ h
            yield Step(pixels, context, before, h, valid, active, births, merges)
            if i+1 < rounds and not self.fixed:
                h, valid, births, merges = self.population(h, valid)

    def loss(self, x, targets, rounds, price):
        if price != 0:
            raise ValueError("terminal supervision has no work penalty")
        return objective(self, x, targets, rounds)

    @torch.inference_mode()
    def predict(self, x, rounds):
        if self.training:
            raise ValueError("eval mode required")
        for end in self.trace(x, rounds):
            pass
        out = [self.decode(i, end.context[:, i], end.pixels) for i in range(3)]
        return out, dict(steps=x.new_full((len(x), 3), rounds, dtype=torch.long))


def diversity(values, valid, mode):
    values = values.masked_fill(~valid[..., None], 0.)
    if mode == "votes":
        values = values.transpose(1, 2)
    unit = nn.functional.normalize(values, dim=-1)
    similarity = (unit @ unit.transpose(1, 2)).square()
    similarity = similarity.masked_fill(torch.eye(unit.size(1), device=unit.device, dtype=torch.bool), 0.)
    n = valid.sum(1)
    count = (n*(n-1)).clamp_min(1) if mode == "decorrelate" else unit.size(1)*(unit.size(1)-1)
    return ((n > 1)*similarity.sum((1, 2))/count).mean()


def objective(model, x, labels, rounds):
    for end in model.trace(x, rounds):
        pass
    loss = model.errors(end.context, end.pixels, labels).mean()
    if model.mode in ("votes", "decorrelate"):
        values = end.state
        if model.mode == "votes":
            values = model.vote(values).masked_fill(~end.valid[..., None], -torch.inf).softmax(1)
        loss = loss + .01*diversity(values, end.valid, model.mode)
    return loss


def train(data, folder, mode, seed):
    torch.manual_seed(seed)
    x, *y = data
    model = Recurrent(mode).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)
    order = torch.Generator(device=x.device).manual_seed(seed)
    rng = random.Random(seed)
    epochs = EPOCHS[seed]
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = .0002 + .0009*(1+math.cos(math.pi*min(epoch, 23)/23))
        losses, depths = [], []
        for ids in torch.randperm(len(x), generator=order, device=x.device).split(128):
            depth = budget(mode, epoch, epochs, rng.randint(1, 8))
            opt.zero_grad()
            loss = objective(model, x[ids], [t[ids] for t in y], depth)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            depths.append(depth)
        if not torch.isfinite(torch.stack(losses)).all():
            raise RuntimeError("nonfinite objective")
        print(json.dumps(dict(mode=mode, seed=seed, epoch=epoch+1, depths=depths,
                              loss=float(torch.stack(losses).mean()))), flush=True)
    with (folder/f"{mode}-{seed}.pt").open("xb") as file:
        torch.save(model.state_dict(), file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--population", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.4)
    data = load(args.root, partition(splits(args.root)[0])[0])
    for seed in EPOCHS:
        for mode in (STUDY if args.population else MODES):
            train(data, args.folder, mode, seed)
