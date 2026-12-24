"""Accuracy, selective computation and latency for paired checkpoints."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from vision.data import read, distort
from vision.model import Classifier


def metrics(pred, truth, first):
    ok = pred == truth
    was = first == truth
    return dict(correct=int(ok.sum()), fixed=int((ok & ~was).sum()), broken=int((was & ~ok).sum()))


@torch.inference_mode()
def latency(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*100)
    return dict(ms256=statistics.median(samples), extra_mb=(torch.cuda.max_memory_allocated()-allocated)/1e6)


@torch.inference_mode()
def evaluate(net, x, y, kind, seed, mode):
    base = dict(kind=kind, seed=seed, mode=mode)
    depth = 32 if kind == "lwm" and mode == "clean" else 4
    trace = torch.cat([net(part, depth).argmax(-1) for part in x.split(256)], 1)
    for t in (1, 2, 4, 8, 16, 32):
        if t > len(trace):
            break
        timing = latency(lambda: net(x[:256], t)) if mode == "clean" else {}
        print(json.dumps(dict(**base, t=t, **metrics(trace[t-1], y, trace[0]), **timing)))
    if kind == "lwm":
        results = [net.adaptive(part, .90) for part in x.split(256)]
        logits, steps = map(torch.cat, zip(*results))
        timing = latency(lambda: net.adaptive(x[:256], .90)) if mode == "clean" else {}
        print(json.dumps(dict(**base, t="early", steps=float(steps.float().mean()),
                              **metrics(logits.argmax(-1), y, trace[0]), **timing)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_float32_matmul_precision("high")
    x, y = (t.cuda() for t in read(args.data, "t10k", 10000))
    for seed in (17, 29, 41):
        for kind in ("cnn", "mlp", "transformer", "single", "lwm"):
            net = Classifier(kind)
            net.load_state_dict(torch.load(args.folder / f"{kind}-{seed}.pt", map_location="cpu", weights_only=True))
            net.cuda().eval()
            evaluate(net, x, y, kind, seed, "clean")
            for mode in ("noise", "blur", "occlusion", "contrast", "missing"):
                evaluate(net, distort(x, mode), y, kind, seed, mode)
