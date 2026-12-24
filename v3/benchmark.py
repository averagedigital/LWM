import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from arithmetic.experiment import measure, rate
from v3.data import TASKS, batch
from v3.models import Baseline, Workspace


def matmul_flops(kind, depth, updates=None):
    """Forward matrix products per graph, counting multiply and add separately."""
    n = 2 * (depth + 1)
    if kind == "gru":
        macs = 2 * (3 * 368 * (103 + 368) + 368 * 3)
    elif kind in ("transformer", "recurrent", "addressed"):
        d = 176 if kind == "transformer" else 352
        layers = 4 if kind == "transformer" else depth
        macs = (7 if kind == "addressed" else 103) * d
        macs += layers * (8*d*d + 2*n*d) + 3*d*(1 if kind == "transformer" else depth+1)
        if kind == "addressed":
            macs += 2*n*32
    else:
        cells = updates if kind.endswith("compact") else depth
        macs = 3*32*128 + 2*n*128 + 7*416
        macs += cells * (6*416 + 6*416*416) + depth*2*n*3 + (depth+1)*416*3
    return 2*n*macs


def train(model, seed, steps, skips):
    opt = torch.optim.AdamW(model.parameters(), fused=True)
    t0 = time.perf_counter()
    first = None
    for i in range(steps):
        depth = i % 8 + 1
        x, y, _ = batch(80, depth, seed*100000 + i, skips=skips)
        y = y.cuda()
        logits, _ = model(x.cuda(), depth)
        labels = y[-len(logits):]
        loss = F.cross_entropy(logits.flatten(0, 2), labels.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.param_groups[0]["lr"] = rate(i+1, steps) / 3
        opt.step()
        if (i+1) % 80 == 0:
            accuracy = (logits[-1].argmax(-1) == y[-1]).float().mean().item()
            if accuracy >= .95 and first is None:
                first = (i+1)*80
            print(seed, i+1, round(loss.item(), 5), accuracy, flush=True)
    torch.cuda.synchronize()
    return dict(train_s=time.perf_counter()-t0, first95_nodes=first,
                train_mb=torch.cuda.max_memory_allocated()/1e6)


@torch.inference_mode()
def evaluate(model, depth, offset=9000000):
    x, y, query = (a.cuda() for a in batch(1280, depth, offset + depth))
    pred, rounds, updates = [], [], []
    for part in x.split(80):
        result, work = model(part, depth)
        pred.append(result[-1].argmax(-1))
        if work is not None:
            rounds.append(work.max(1).values)
            updates.append(work.mean(1))
    found = torch.cat(pred).gather(1, query[:, None]).flatten()
    truth = y[-1].gather(1, query[:, None]).flatten()
    correct = (found == truth).float().view(-1, len(TASKS))
    majority = truth.float().view_as(correct).mean(0)
    stats = dict(depth=depth, accuracy=correct.mean().item(),
                 tasks=dict(zip(TASKS, correct.mean(0).tolist())),
                 majority=torch.maximum(majority, 1-majority).tolist(),
                 pending=(found == 2).float().mean().item())
    if updates:
        stats.update(rounds=torch.cat(rounds).mean().item(), updates=torch.cat(updates).mean().item())
    if depth == 8:
        samples = iter(x.split(1))
        stats["ms"] = measure(lambda: model(next(samples), depth))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--models", nargs="+", default=["workspace", "transformer", "gru", "recurrent", "anchored", "addressed"],
                        choices=["workspace", "transformer", "gru", "recurrent", "anchored", "addressed"])
    parser.add_argument("--skips", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision("high")
    for seed in args.seeds:
        for kind in args.models:
            torch.manual_seed(seed)
            workspace = kind in ("workspace", "anchored")
            model = (Workspace(adaptive=False, anchored=kind == "anchored") if workspace else Baseline(kind)).cuda()
            torch.cuda.reset_peak_memory_stats()
            print(kind, seed, flush=True)
            meta = train(model, seed, args.steps, args.skips)
            torch.save(model.state_dict(), args.out / f"{kind}-{seed}.pt")
            model.eval()
            for variant in (["fixed", "adaptive", "compact"] if workspace else [kind]):
                if workspace:
                    model.adaptive = variant != "fixed"
                    model.compact = variant == "compact"
                label = f"{kind}-{variant}" if workspace else variant
                for depth in (4, 8, 16, 32, 64):
                    row = dict(model=label, seed=seed, params=sum(p.numel() for p in model.parameters()),
                               **meta, **evaluate(model, depth))
                    row["flops"] = matmul_flops(label, depth, row.get("updates"))
                    with (args.out/"metrics.jsonl").open("a") as out:
                        print(json.dumps(row), file=out)
                    print(label, depth, round(row["accuracy"], 4), flush=True)
