"""Learn bracketing and storage choices from operator states before arguments arrive."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core.dynamic import Population
from loops.composition import Hybrid, apply_slots, compile_slots, sample
from loops.operator_bench import score
from loops.reasoning import SEEDS

ACTIONS = [(n,t) for n in (1,2,4,8) for t in ("balanced","left","right")]


class Policy(nn.Module):
    def __init__(self, dynamic):
        super().__init__()
        self.position = nn.Parameter(torch.randn(8,32)*.1)
        self.encode = nn.Sequential(nn.Linear(32,32), nn.GELU())
        self.population = Population(32, 16) if dynamic else None
        self.head = nn.Sequential(nn.Linear(32,64), nn.GELU(), nn.Linear(64,len(ACTIONS)))

    def forward(self, slots):
        h = self.encode(slots+self.position)
        valid = torch.ones_like(h[...,0], dtype=torch.bool)
        split = merge = h.new_zeros(len(h))
        if self.population is not None:
            h, valid, split, merge = self.population(h, valid)
        pooled = (h*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
        return self.head(pooled), split, merge


def prepare_selected(m, ids, choices):
    bank = []
    for i, (n,t) in enumerate(ACTIONS):
        rows = torch.where(choices == i)[0]
        if len(rows):
            bank.append((rows, compile_slots(m, ids[rows], n, t)))
    return bank


def answer_selected(m, bank, x):
    result = torch.empty_like(x)
    for rows, slots in bank:
        result[rows] = apply_slots(m, slots, x[rows])
    return result


@torch.no_grad()
def targets(m, data):
    ids,x,y = data
    rates = []
    for count, tree in ACTIONS:
        pred = apply_slots(m, compile_slots(m, ids, count, tree), x)
        rates.append(((pred-y).abs().amax(-1) <= .1).float().mean(1))
    return torch.stack(rates,1)


@torch.no_grad()
def evaluate(m, policy, data, rates):
    ids,x,y = data
    logits, split, merge = policy(compile_slots(m, ids, 8, "balanced"))
    counts = logits.new_tensor([n for n,t in ACTIONS])
    result = dict(splits=float(split.float().mean()), merges=float(merge.float().mean()))
    for label, limit, price in (("single", 1, 0.), ("four", 4, .05),
                                ("priced", 8, .10), ("free", 8, 0.)):
        costs = (counts*price).masked_fill(counts > limit, torch.inf)
        choice = (logits-costs).argmax(1)
        bank = prepare_selected(m, ids, choice)
        pred = answer_selected(m, bank, x)
        stats = score(pred, y)
        if abs(stats["accuracy"]-float(rates.gather(1,choice[:,None]).mean())) > 1e-4:
            raise ValueError("selected execution differs from reference")
        stats.update(slots=float(counts[choice].mean()), actions=choice.bincount(minlength=len(ACTIONS)).tolist(),
                     oracle_utility=float((rates-costs).amax(1).mean()),
                     utility=stats["accuracy"]-price*float(counts[choice].mean()),
                     best_fixed_utility=float((rates.mean(0)-costs).max()))
        result[label] = stats
    return result


def run(weights, output):
    output.mkdir(parents=True)
    for seed in SEEDS:
        m = Hybrid(True).cuda().eval().requires_grad_(False)
        m.load_state_dict(torch.load(weights/f"{seed}-shear-hybrid.pt", weights_only=True))
        train = sample(8, seed*10000+5000, True, False, 8192, 32)
        h = compile_slots(m, train[0], 8, "balanced")
        labels = targets(m, train)
        tests = {d:sample(d, 80100+d, True, True, 512, 32) for d in (8,16,32,64)}
        rates = {d:targets(m, test) for d,test in tests.items()}
        for dynamic in (False, True):
            torch.manual_seed(seed)
            policy = Policy(dynamic).cuda()
            opt = torch.optim.AdamW(policy.parameters(), lr=.003)
            g = torch.Generator(device="cuda").manual_seed(seed)
            for _ in range(1200):
                idx = torch.randint(len(h), (128,), generator=g, device="cuda")
                loss = F.mse_loss(policy(h[idx])[0], labels[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            policy.eval()
            results = {d:evaluate(m,policy,test,rates[d]) for d,test in tests.items()}
            tag = f"{seed}-{'population' if dynamic else 'fixed'}"
            print(tag, results[16]["priced"], flush=True)
            (output/f"{tag}.json").write_text(json.dumps(results, allow_nan=False))
            torch.save(policy.state_dict(), output/f"{tag}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
