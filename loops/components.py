"""One-at-a-time controls for the single-slot graph Transition."""
import argparse
from pathlib import Path

import torch
from torch import nn

from loops.chain import Chain, run

CASES = ("transition", "mlp", "always", "unrouted", "unnormalized", "simple")


class Update(nn.Sequential):
    def forward(self, message, state):
        return super().forward(torch.cat((message, state), -1))


def build(case):
    if case not in CASES:
        raise ValueError(case)
    model = Chain("transition")
    core = model.core
    if case in ("mlp", "simple"):
        # Match the GRU's 3 * (8 + 8) * 8 matrix MACs per slot.
        core.update = Update(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8))
    if case in ("unnormalized", "simple"):
        core.norm = nn.Identity()
    # Keep the projections in the forward budget. A zero routing score
    # selects the first category (no link) under the hard argmax.
    if case in ("unrouted", "simple"):
        core.router.requires_grad_(False)
        core.router.weight.zero_()
        core.router.bias.zero_()
    if case in ("always", "simple"):
        core.activate.requires_grad_(False)
        core.activate.weight.zero_()
        core.activate.bias.zero_()
        core.activate.bias[1] = 1
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args().output, CASES, build)
