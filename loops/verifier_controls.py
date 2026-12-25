"""Answer-disjoint and evidence-reading controls for the frozen QA verifier."""
import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn

from loops.context_reader import D, SEEDS
from loops.musique import answers
from loops.revisions import Verifier, calibrate, fit, folds, load, rules, select


def components(rows):
    """Connect all questions that share a question string or an answer alias."""
    parent = list(range(len(rows)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (q, names) in enumerate(rows):
        for kind, text in [("q", q), *(("a", name) for name in names)]:
            key = kind, text.strip().lower()
            if key[1]:
                parent[root(i)] = root(seen.setdefault(key, i))
    return [root(i) for i in range(len(rows))]


def dynamics(x):
    return x[..., :4+D]


class Reader(Verifier):
    def __init__(self, x):
        super().__init__(x)
        self.keys = nn.Linear(384, 16, bias=False)
        self.values = nn.Linear(384, 16, bias=False)

    def forward(self, candidate, incumbent):
        raise ValueError("use read with memory before comparing candidates")

    def read(self, x, memory):
        z = self.encode(x)
        query = z[..., 4:]
        memory = memory.float()
        weights = (query @ self.keys(memory).transpose(1, 2)/4).softmax(-1)
        return torch.cat((z[..., :4], query+weights @ self.values(memory)), -1)


def blocks(folder, ids):
    batches = [torch.load(p, weights_only=True, map_location="cpu") for p in sorted(folder.glob("*.pt"))]
    if [name for batch in batches for name in batch["ids"]] != ids:
        raise ValueError("evidence and trajectories disagree")
    return torch.cat([b["blocks"] for b in batches])


def partition(data, train, held, dev):
    rows = {}
    for part in ("train", "dev"):
        with (data/f"musique_ans_v1.0_{part}.jsonl").open() as source:
            for line in source:
                r = json.loads(line)
                rows[r["id"]] = r["question"], answers(r)
    ids = train+held+dev
    if len(set(ids)) != len(ids):
        raise ValueError("overlapping IDs")
    seen = set()
    for part in (train, held, dev):
        questions = {rows[i][0].strip().lower() for i in part}
        if seen & questions:
            raise ValueError("question overlap")
        seen.update(questions)
    labels = components([rows[i] for i in train+held])
    reserved = set(labels[len(train):])
    keep = [i for i in range(len(train)) if labels[i] not in reserved]
    matched = sorted(random.Random(307).sample(range(len(train)), len(keep)))
    group = folds([str(labels[i]) for i in keep])
    ordinary = folds([rows[train[i]][0] for i in matched])

    def names(part):
        return {s.strip().lower() for i in part for s in rows[i][1] if s.strip()}

    known = names([train[i] for i in keep])
    if known & names(held):
        raise ValueError("answer overlap")
    used = known | names(held)
    clean = [not bool(names([i]) & used) for i in dev]
    return keep, matched, group, ordinary, clean


@torch.no_grad()
def measure(model, x, texts, labels, threshold, memory):
    z = model.encode(x) if memory is None else model.read(x, memory)
    history = select(model.compare, z, texts, threshold).cpu()
    i, j = torch.triu_indices(4, 4, offset=1)
    gain = model.compare(z[:, j], z[:, i]).cpu()
    delta = labels[:, j, 1]-labels[:, i, 1]
    mask = delta != 0
    return dict(choices=history.tolist(),
                sign=float((gain[mask].sign() == delta[mask].sign()).float().mean()),
                mse=float((gain-delta).square().mean()), zero=float(delta.square().mean()))


def experiment(key, variant, train, held, dev, indices, group, memory, output):
    seed = int(key.split("-")[0])
    tx, _, ty = train
    hx, ht, hy = held
    dx, dt, dy = dev
    if variant == "v3":
        tx, hx, dx = map(dynamics, (tx, hx, dx))
    x, y = tx[indices].cuda(), ty[indices, :, 1].cuda()
    hx, dx = hx.cuda(), dx.cuda()
    factory = Reader if memory else Verifier
    train_mem, held_mem, dev_mem = memory or (None, None, None)
    group = torch.tensor(group, device="cuda")
    cv = []
    for i in range(3):
        train_mask = group != i
        valid = (x[~train_mask], y[~train_mask])
        if memory:
            valid += (train_mem[~train_mask],)
        cv.append(fit(x[train_mask], y[train_mask], seed, 10, valid, factory=factory,
                      memory=train_mem[train_mask] if memory else None))
    curve = torch.tensor(cv).mean(0)
    if not curve.isfinite().all():
        raise ValueError("nonfinite cross-validation loss")
    epochs = int(curve.argmin())+1
    model = fit(x, y, seed, epochs, factory=factory, memory=train_mem)
    with torch.no_grad():
        encoded = model.read(hx, held_mem) if memory else model.encode(hx)
        _, threshold = calibrate(model.compare, encoded, ht, hy[:, :, 1].cuda())
    simple = rules(hx.cpu())
    rule = max(simple, key=lambda k: float(hy[torch.arange(len(ht)), simple[k], 1].mean()))
    result = dict(epochs=epochs, cv=cv, threshold=threshold, rule=rule,
                  held=measure(model, hx, ht, hy, threshold, held_mem),
                  dev=measure(model, dx, dt, dy, threshold, dev_mem))
    if memory:
        swapped = dev_mem.roll(len(dx)//2, 0)
        result["swapped"] = measure(model, dx, dt, dy, threshold, swapped)
    result["confidence"] = rules(dx.cpu())["confidence"].tolist()
    path = output/f"{key}-{variant}"
    torch.save(dict(weights=model.state_dict(), threshold=threshold), path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(result, allow_nan=False))
    choices = torch.tensor(result["dev"]["choices"])[:, -1]
    print(key, variant, epochs, rule, threshold, result["dev"]["sign"],
          float(dy[torch.arange(len(dt)), choices, 1].mean()), flush=True)


def run(data, traces, evidence, output):
    keys = [f"{s}-{mode}" for mode in ("stop", "dynamic") for s in SEEDS]
    train_ids, train = load(traces/"train", keys)
    held_ids, held = load(traces/"held", keys)
    dev_ids, dev = load(traces/"dev", keys)
    keep, matched, group, ordinary, clean = partition(data, train_ids, held_ids, dev_ids)
    print("fit, held, dev, alias-disjoint dev", len(keep), len(held_ids), len(dev_ids), sum(clean), flush=True)
    output.mkdir(parents=True)
    manifest = dict(train=train_ids, keep=keep, matched=matched, group=group, ordinary=ordinary,
                    held=held_ids, dev=dev_ids, clean=clean)
    (output/"split.json").write_text(json.dumps(manifest))
    for variant in ("matched", "v2", "v3", "v4"):
        memory = None
        if variant == "v4":
            memory = (blocks(evidence/"train", train_ids)[keep].cuda(),
                      blocks(evidence/"held", held_ids).cuda(), blocks(evidence/"dev", dev_ids).cuda())
        indices, groups = (matched, ordinary) if variant == "matched" else (keep, group)
        for key in keys:
            experiment(key, variant, train[key], held[key], dev[key], indices, groups, memory, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "traces", "evidence", "output"):
        parser.add_argument(name, type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
