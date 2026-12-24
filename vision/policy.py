"""Audit learned decisions against forced passes and slot disagreement."""
import argparse
import json
from pathlib import Path

import torch

from vision.data import read, distort
from vision.evaluate import latency
from vision.model import Classifier


def expected_correct(forced, exits):
    """Mean over all assignments of the observed exit rounds to the same inputs."""
    return sum(a*b for a, b in zip(forced, exits, strict=True)) / sum(exits)


def report(pred, stats, trace, y):
    forced = [int((r.output.argmax(1) == y).sum()) for r in trace]
    steps = stats["rounds"]
    verdicts = trace[0].branches.argmax(-1)
    disagreement = (verdicts != verdicts[:, :1]).any(1)
    exits = torch.bincount(steps, minlength=len(trace)+1)[1:].tolist()
    rows = torch.arange(len(y), device=y.device)
    uniform = torch.stack([t.branches.mean(1) for t in trace])[steps-1, rows]
    dense = torch.stack([t.output for t in trace])[steps-1, rows]
    return dict(uniform=int((uniform.argmax(1) == y).sum()),
                compact_disagreement=int((dense.argmax(1) != pred.argmax(1)).sum()),
                expected_random=expected_correct(forced, exits),
                width_range=[int(trace[0].active.sum(1).min()), int(trace[0].active.sum(1).max())],
                correct=int((pred.argmax(1) == y).sum()), forced=forced,
                exits=exits,
                disagree=int(disagreement.sum()),
                **{k: float(v.float().mean()) for k, v in stats.items()})


@torch.inference_mode()
def evaluate(model, x, y):
    outputs, counters, traces = [], [], []
    for batch in x.split(256):
        z, stats = model.adaptive(batch)
        outputs.append(z)
        counters.append(stats)
        traces.append(model(batch))
    pred = torch.cat(outputs)
    stats = {k: torch.cat([s[k] for s in counters]) for k in counters[0]}
    trace = []
    for parts in zip(*traces):
        trace.append(type(parts[0])(*(torch.cat(t) for t in zip(*parts))))
    return report(pred, stats, trace, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.set_float32_matmul_precision("high")
    x, y = (t.cuda() for t in read(args.data, "t10k", 10000))
    for seed in (17, 29, 41):
        for kind in ("free", "priced"):
            net = Classifier("policy")
            net.load_state_dict(torch.load(args.folder / f"{kind}-{seed}.pt", map_location="cpu", weights_only=True))
            net.cuda().eval()
            for mode in ("clean", "noise", "blur", "occlusion", "contrast", "missing"):
                batch = x if mode == "clean" else distort(x, mode)
                timing = latency(lambda: net.adaptive(batch[:256])) if mode == "clean" else {}
                print(json.dumps(dict(kind=kind, seed=seed, mode=mode, **timing, **evaluate(net, batch, y))))
