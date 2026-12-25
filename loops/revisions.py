"""Fit an online pairwise verifier on frozen four-round trajectories."""
import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from loops.context_reader import SEEDS


def folds(questions):
    names = [q.strip().lower() for q in questions]
    unique = sorted(set(names))
    random.Random(307).shuffle(unique)
    group = {name: i % 3 for i, name in enumerate(unique)}
    return [group[q] for q in names]


class Verifier(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("mean", x.mean((0, 1)))
        self.register_buffer("scale", x.std((0, 1)).clamp_min(.01))
        self.embed = nn.Linear(x.size(-1)-4, 16)
        self.score = nn.Sequential(nn.Linear(40, 32), nn.GELU(), nn.Linear(32, 1))

    def encode(self, x):
        x = ((x-self.mean)/self.scale).clamp(-8, 8)
        return torch.cat((x[..., :4], self.embed(x[..., 4:]).tanh()), -1)

    def forward(self, candidate, incumbent):
        return self.compare(self.encode(candidate), self.encode(incumbent))

    def compare(self, a, b):
        return (self.score(torch.cat((a, b), -1))-self.score(torch.cat((b, a), -1))).squeeze(-1)


@torch.no_grad()
def select(compare, x, texts, threshold):
    best = torch.zeros(len(x), dtype=torch.long, device=x.device)
    row = torch.arange(len(x), device=x.device)
    ids = torch.tensor([[r.index(a) for a in r] for r in texts], device=x.device)
    history = [best]
    for t in range(1, x.size(1)):
        gain = compare(x[:, t], x[row, best])
        accept = (gain > threshold) & (ids[:, t] != ids[row, best])
        best = torch.where(accept, t, best)
        history.append(best)
    return torch.stack(history, 1)


def pair_loss(model, x, y, memory=None):
    i, j = torch.triu_indices(4, 4, offset=1, device=x.device)
    if memory is not None:
        z = model.read(x, memory)
        return F.mse_loss(model.compare(z[:, j], z[:, i]), y[:, j]-y[:, i])
    return F.mse_loss(model(x[:, j], x[:, i]), y[:, j]-y[:, i])


def fit(x, y, seed, epochs, validation=None, *, factory=Verifier, memory=None):
    torch.manual_seed(seed)
    model = factory(x).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    curve = []
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=x.device).split(256):
            value = pair_loss(model, x[batch], y[batch], None if memory is None else memory[batch])
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
        if validation is not None:
            with torch.no_grad():
                curve.append(float(pair_loss(model, *validation)))
    if validation is not None:
        return curve
    return model.eval()


def load(folder, keys):
    batches = [torch.load(p, weights_only=True, map_location="cpu") for p in sorted(folder.glob("*.pt"))]
    ids = [name for b in batches for name in b["ids"]]
    if not ids or len(ids) != json.loads((folder/"count.json").read_text()) or len(set(ids)) != len(ids):
        raise ValueError("incomplete or duplicated trajectories")
    data = {}
    for key in keys:
        features, texts, labels = zip(*(b[key] for b in batches))
        data[key] = torch.cat(features), [r for t in texts for r in t], torch.cat(labels)
    return ids, data


def rules(x):
    return {**{f"round{i+1}": torch.full((len(x),), i, device=x.device) for i in range(4)},
            "confidence": x[:, :, 0].argmax(1)}


def calibrate(model, x, texts, y):
    row = torch.arange(len(x), device=x.device)
    simple = rules(x)
    rule = max(simple, key=lambda k: float(y[row, simple[k]].mean()))
    thresholds = (0., .01, .025, .05, .1, .2)
    threshold = max(thresholds, key=lambda p: float(y[row, select(model, x, texts, p)[:, -1]].mean()))
    return rule, threshold


def run(data, traces, output):
    keys = [f"{s}-{mode}" for mode in ("stop", "dynamic") for s in SEEDS]
    train_ids, train = load(traces/"train", keys)
    held_ids, held = load(traces/"held", keys)
    dev_ids, dev = load(traces/"dev", keys)
    questions = {}
    for part in ("train", "dev"):
        with (data/f"musique_ans_v1.0_{part}.jsonl").open() as source:
            for line in source:
                r = json.loads(line)
                if r["id"] in questions:
                    raise ValueError("duplicate question ID")
                questions[r["id"]] = r["question"].strip().lower()
    seen = set()
    for ids in (train_ids, held_ids, dev_ids):
        names = {questions[i] for i in ids}
        if seen & names:
            raise ValueError("question overlap")
        seen.update(names)
    group = torch.tensor(folds([questions[i] for i in train_ids]), device="cuda")
    output.mkdir(parents=True)
    for key in keys:
        seed = int(key.split("-")[0])
        x, _, targets = train[key]
        x, y = x.cuda(), targets[:, :, 1].cuda()
        cv = [fit(x[group != i], y[group != i], seed, 10, (x[group == i], y[group == i]))
              for i in range(3)]
        curve = torch.tensor(cv).mean(0)
        if not curve.isfinite().all():
            raise ValueError("nonfinite cross-validation loss")
        epochs = int(curve.argmin())+1
        model = fit(x, y, seed, epochs)
        hx, ht, hy = held[key]
        rule, threshold = calibrate(model, hx.cuda(), ht, hy[:, :, 1].cuda())
        torch.save(dict(weights=model.state_dict(), threshold=threshold), output/f"{key}.pt")
        dx, dt, dy = dev[key]
        history = select(model, dx.cuda(), dt, threshold).cpu()
        row = torch.arange(len(dx))
        choices = rules(dx)
        choices["verifier"] = history[:, -1]
        scores = {k: dy[row, idx].mean(0).tolist() for k, idx in choices.items()}
        print(key, epochs, rule, threshold, scores, flush=True)
        result = dict(rule=rule, threshold=threshold, epochs=epochs, cv=cv, scores=scores,
                      ids=dev_ids, choices=history.tolist(), confidence=choices["confidence"].tolist())
        (output/f"{key}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "traces", "output"):
        parser.add_argument(name, type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
