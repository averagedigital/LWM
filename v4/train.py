"""One queried bit per graph. Training never receives execution traces."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from arithmetic.experiment import rate
from v3.benchmark import evaluate
from v3.data import batch
from v3.models import Workspace
from v4.model import Routed, encode_references


def answer_batch(size, depth, seed):
    return batch(size, depth, seed, skips=True, answer_only=True)


def objective(logits, query, target):
    return F.cross_entropy(logits[torch.arange(len(query), device=query.device), query], target)


def train_depth(i, warmup):
    return 1 if i < warmup else (i - warmup) % 8 + 1


def train(model, seed, steps, warmup):
    opt = torch.optim.AdamW(model.parameters(), fused=True)
    for i in range(steps):
        depth = train_depth(i, warmup)
        x, query, y = (t.cuda() for t in answer_batch(80, depth, seed*100000 + i))
        logits, _ = model(encode_references(x) if isinstance(model, Routed) else x, depth)
        loss = objective(logits[-1], query, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.param_groups[0]["lr"] = rate(i+1, steps) / 3
        opt.step()
        if (i+1) % 400 == 0:
            print(seed, i+1, loss.item(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--encoded", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--mixing", action="store_true")
    args = parser.parse_args()
    if args.mixing and not args.encoded:
        parser.error("--mixing requires --encoded")
    if not 0 <= args.warmup < args.steps or args.steps < 2:
        parser.error("require steps >= 2 and 0 <= warmup < steps")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision("high")
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        model = (Routed(args.mixing) if args.encoded else Workspace(adaptive=False, anchored=True)).cuda()
        train(model, seed, args.steps, args.warmup)
        torch.save(model.state_dict(), args.out / f"{seed}.pt")
        model.eval()
        def evaluation(x, depth):
            return model(encode_references(x) if args.encoded else x, depth)

        for d in (8, 64):
            row = dict(seed=seed, **evaluate(evaluation, d, 15000813))
            with (args.out/"metrics.jsonl").open("a") as out:
                print(json.dumps(row), file=out)
            print(seed, d, row["accuracy"], flush=True)
