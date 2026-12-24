"""Paired training using the v4 answer-only objective and identical input streams."""
import argparse
from pathlib import Path

import torch

from loops.models import build
from v4.train import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision("high")
    print(torch.__version__, args, flush=True)
    for name in ("v4", "dynamic", "hybrid", "loop"):
        torch.manual_seed(args.seed)
        net = build(name).cuda()
        print(name, sum(p.numel() for p in net.parameters()), flush=True)
        train(net, args.seed, args.steps, 0)
        torch.save(net.state_dict(), args.folder / f"{name}.pt")
