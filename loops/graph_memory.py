"""Frozen task transfer, episodic retrieval and rehearsal on disjoint program families."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from loops.reasoning import Block, SEEDS, STEPS, examples, train


def rehearse(old, new):
    n = len(old[0])//4
    return tuple(torch.cat((a[:n], b[n:])) for a, b in zip(old, new, strict=True))


def lookup(bank, labels, queries, k=5):
    similarity = F.normalize(queries) @ F.normalize(bank).T
    return labels[similarity.topk(k).indices].mode(1).values


def stream(tasks, n, seed, size=96):
    return [examples(size, 8, seed+i, task=tasks[i % len(tasks)], device="cuda") for i in range(n)]


@torch.no_grad()
def encode(model, batches):
    out = []
    for x, e, y, q, _ in batches:
        z, h = model(x, e, 8, 8)
        row = torch.arange(len(x), device=x.device)
        out.append((h[-1][row,q], y[row,q], z[-1,row,q].argmax(1)))
    return tuple(map(torch.cat, zip(*out)))


def run(output):
    output.mkdir(parents=True)
    source, target = (2, 4), (0, 1, 3)
    tests = [stream(t, len(t), 802001+10*i, 1000) for i,t in enumerate((source,target))]
    for seed in SEEDS:
        a = stream(source, STEPS, 10000*seed)
        b = stream(target, 120, 10000*seed+1000)
        torch.manual_seed(seed)
        m = Block().cuda()
        random_core = deepcopy(m)
        train(m, a, "adaptive", 2)
        replay = [rehearse(old, new) for old,new in zip(a[:len(b)], b, strict=True)]
        results = {}
        for name, model, updates in (("random", random_core, []), ("frozen", m, []),
                                     ("scratch", deepcopy(random_core), b), ("tuned", deepcopy(m), b),
                                     ("replay", deepcopy(m), replay)):
            if updates:
                train(model, updates, "adaptive", 2)
            results[name] = []
            for test in tests:
                h, y, predicted = encode(model, test)
                results[name].append((y == predicted).int().tolist())
            if name == "frozen":
                bank, labels, _ = encode(model, a[:6]+b[:6])
                results["episodic"] = []
                for test in tests:
                    h, y, _ = encode(model, test)
                    results["episodic"].append((lookup(bank, labels, h)==y).int().tolist())
            torch.save(model.state_dict(), output/f"{seed}-{name}.pt")
        (output/f"{seed}.json").write_text(json.dumps(results))
        print(seed, {k: [round(sum(r)/len(r),4) for r in v] for k,v in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args().output)
