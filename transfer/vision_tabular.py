"""Frozen Fashion-MNIST workspace versus an identically shaped random control."""
import argparse
from pathlib import Path

import torch

from tabular.regression import Regressor, benchmark
from vision.model import Classifier


def frozen(columns, seed, checkpoint, *, classes=None):
    torch.manual_seed(seed)
    model = Regressor(columns, width=64, slots=16)
    if classes is not None:
        model.core.head = torch.nn.Linear(64, classes)
    if checkpoint is not None:
        source = Classifier("policy")
        source.load_state_dict(checkpoint)
        source.block.head = model.core.head
        model.core = source.block
    model.core.requires_grad_(False)
    model.core.head.requires_grad_(True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    for seed in (17, 29, 41):
        state = torch.load(args.folder / f"priced-{seed}.pt", map_location="cpu", weights_only=True)
        benchmark(seed, {"random": frozen(10, seed, None), "vision": frozen(10, seed, state)})
