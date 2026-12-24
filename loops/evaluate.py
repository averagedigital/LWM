"""Compare paired graphs at equal rounds and a v4 forward matrix FLOP ceiling."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from loops.controller import teach
from loops.models import build
from v3.data import batch


def cost(name, depth, rounds):
    n = 2 * (depth + 1)
    addr = 3*32*128 + 2*n*128
    if name in ("hybrid", "loop"):
        first = 103*352 if name == "loop" else 7*352 + addr
        step = 8*352**2 + 2*n*352
        if name == "hybrid":
            step += 6*n + 6*352
        return 2*n*(first + step*rounds + (rounds+1)*352*3)
    if name not in ("dynamic", "v4"):
        raise ValueError(name)
    step = 6*416**2 + 6*416 + 6*n
    routing = addr if name == "v4" else rounds*(addr + 3*256)
    return 2*n*(routing + 7*416 + step*rounds + (rounds+1)*416*3)


def budget(name, depth):
    start = cost(name, depth, 0)
    return (cost("v4", depth, depth)-start) // (cost(name, depth, 1)-start)


def score(pred, truth, q):
    ok = pred == truth
    return tuple(int(t.sum()) for t in (ok.gather(1, q[:, None]), ok.all(1), ok))


@torch.inference_mode()
def run(net, x, rounds, controller=False):
    if controller:
        out, masks, _ = net.execute(x, rounds + 1)
        widths = (torch.stack(masks).sum(-1) if masks else x.new_zeros(1, len(x)))
        stats = dict(rounds=(widths > 0).sum(0).float().mean().item(),
                     peak_width=widths.max(0).values.float().mean().item(),
                     updates=widths.sum().item()/len(x))
        return out.argmax(-1).masked_fill(~out.isfinite().any(-1), -1), stats
    for z, _ in net.iterate(x, rounds):
        pass
    return z.argmax(-1), {}


def measure(net, x, depth, controller):
    run(net, x, depth, controller)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        run(net, x, depth, controller)
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000)
    return dict(ms=statistics.median(samples), peak_mb=torch.cuda.max_memory_allocated()/1e6)


def evaluate(name, folder, depths, seed):
    torch.manual_seed(seed)
    net = build(name)
    ctrl = name == "controller"
    path = folder / ("dynamic.pt" if ctrl else f"{name}.pt")
    (net.executor if ctrl else net).load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if ctrl:
        teach(net)
        torch.save(net.gate.state_dict(), folder / f"gate-{seed}.pt")
    net.cuda().eval()
    for d in depths:
        size = 320 if d <= 64 else (40 if d <= 256 else 5)
        x, trace, q = batch(size, d, 31000000+d)
        x = x.cuda()
        metrics = measure(net, x[:1], d, ctrl)
        for r in sorted({d} if ctrl else {d, budget(name, d)}, reverse=True):
            pred, stats = run(net, x, r, ctrl)
            query, entire, nodes = score(pred.cpu(), trace[-1], q)
            print(json.dumps(dict(model=name, depth=d, steps=r, n=size, correct=query,
                                  entire=entire, nodes=nodes, **stats,
                                  **(metrics if r == d else {}))), flush=True)
        del x, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--depths", nargs="+", type=int, default=[2**i for i in range(3, 11)])
    parser.add_argument("--models", nargs="+", default=["v4", "dynamic", "hybrid", "loop", "controller"])
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.30)
    for name in args.models:
        evaluate(name, args.folder, args.depths, args.seed)
