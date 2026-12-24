"""One persistent context per task alongside the evolving workspace."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vision.segmentation.distill import partition
from vision.segmentation.rounds import EPOCHS, STUDY, Recurrent
from vision.segmentation.train import load, scores, splits


class SolutionMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = nn.ModuleList(nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
                                   for _ in range(3))

    def logits(self, saved, current):
        features = torch.cat((saved, current), -1)
        return torch.cat([gate(features[..., i, :]) for i, gate in enumerate(self.gates)], -1)

    def forward(self, saved, current):
        write = self.logits(saved, current) > 0
        return torch.where(write[..., None], current, saved), write


def train_memory(model, data, epochs=20):
    if model.training or epochs < 1:
        raise ValueError("eval backbone and positive epochs required")
    x, *labels = data
    states, errors = [], []
    with torch.no_grad():
        for ids in torch.arange(len(x), device=x.device).split(128):
            y = [t[ids] for t in labels]
            history = list(model.trace(x[ids], 8))
            states.append(torch.stack([s.context for s in history], 1))
            errors.append(torch.stack([model.errors(s.context, s.pixels, y) for s in history], 1))
    contexts, err = torch.cat(states), torch.cat(errors)
    old, new = torch.triu_indices(8, 8, offset=1, device=x.device)
    gain = err[:, old]-err[:, new]
    scale = gain.abs().mean((0, 1)).clamp_min(1e-8)
    memory = SolutionMemory().to(x.device)
    opt = torch.optim.AdamW(memory.parameters(), lr=.002)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), device=x.device).split(128):
            opt.zero_grad()
            c, g = contexts[ids], gain[ids]
            logits = memory.logits(c[:, old], c[:, new])
            loss = F.binary_cross_entropy_with_logits(logits, (g > 0).float(), weight=g.abs()/scale)
            loss.backward()
            opt.step()
        if not loss.isfinite():
            raise RuntimeError("nonfinite write loss")
    return memory.eval()


@torch.inference_mode()
def predict(model, memory, x):
    if model.training or memory.training:
        raise ValueError("eval mode required")
    trace = model.trace(x, 8)
    first = next(trace)
    saved = first.context
    chosen = x.new_ones((len(x), 3), dtype=torch.long)
    for t, step in enumerate(trace, 2):
        saved, write = memory(saved, step.context)
        chosen = torch.where(write, t, chosen)
    return [model.decode(i, saved[:, i], first.pixels) for i in range(3)], chosen


def evaluate(model, memory, data):
    x, *labels = data
    out, chosen = zip(*(predict(model, memory, b) for b in x.split(128)))
    predictions = [torch.cat(a) for a in zip(*out)]
    if not all(p.isfinite().all() for p in predictions):
        raise RuntimeError("nonfinite predictions")
    return dict(scores=scores(predictions, labels), steps=torch.cat(chosen).float().mean(0).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.35)
    trainval, test = splits(args.root)
    train, val = partition(trainval)
    training, validation, held = [load(args.root, r) for r in (train, val, test)]
    for seed in EPOCHS:
        for mode in STUDY:
            name = f"{mode}-{seed}.pt"
            model = Recurrent(mode).eval().cuda()
            model.load_state_dict(torch.load(args.models/name, weights_only=True, map_location="cpu"))
            torch.manual_seed(seed)
            memory = train_memory(model, training)
            with (args.output/name).open("xb") as file:
                torch.save(memory.state_dict(), file)
            print(json.dumps(dict(mode=mode, seed=seed, validation=evaluate(model, memory, validation),
                                  test=evaluate(model, memory, held)), allow_nan=False), flush=True)
