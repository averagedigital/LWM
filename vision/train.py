"""Paired Fashion-MNIST runs. No test-set selection."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from core.adaptive import objective
from vision.data import read
from vision.model import Classifier


def batches(n, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    for _ in range(6):
        yield from torch.randperm(n, device=device, generator=generator).split(512)


def train(kind, seed, x, y, folder):
    torch.manual_seed(seed)
    policy = kind in ("free", "priced")
    model = Classifier("policy" if policy else kind).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)
    total = 6*math.ceil(len(x)/512)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, ids in enumerate(batches(len(x), seed, x.device)):
        opt.param_groups[0]["lr"] = .002*(.55 + .45*math.cos(math.pi*i/(total-1)))
        opt.zero_grad(set_to_none=True)
        logits = model(x[ids])
        if policy:
            loss = objective(logits, y[ids], .002 if kind == "priced" else 0.)
        else:
            loss = F.cross_entropy(logits.flatten(0, 1), y[ids].repeat(len(logits)))
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite training loss")
    torch.save(model.state_dict(), folder / f"{kind}-{seed}.pt")
    print(json.dumps(dict(kind=kind, seed=seed, seconds=elapsed, loss=loss.item(),
                          params=sum(p.numel() for p in model.parameters()))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--policy", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_float32_matmul_precision("high")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    x, y = (t.cuda() for t in read(args.data, "train", 60000))
    kinds = ("free", "priced") if args.policy else ("cnn", "mlp", "transformer", "single", "lwm")
    for seed in (17, 29, 41):
        for kind in kinds:
            train(kind, seed, x, y, args.folder)
