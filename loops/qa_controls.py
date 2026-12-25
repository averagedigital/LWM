"""Intervene on frozen readers and retain paired per-question predictions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn

from loops.musique import evaluate, restore, validation

CASES = ("links", "gate", "carry", "norm", "vote", "once", "stop", "population",
         "one", "bypass", "rank", "local")


class Fresh(nn.Module):
    def __init__(self, update):
        super().__init__()
        self.update = update

    def forward(self, message, h):
        return self.update(message, torch.zeros_like(h))


@torch.no_grad()
def variant(model, case):
    if case not in CASES:
        raise ValueError(case)
    m = deepcopy(model)
    if case == "links":
        m.core.router.weight.zero_()
        m.core.router.bias.zero_()
    elif case == "gate":
        m.core.activate.weight.zero_()
        m.core.activate.bias.zero_()
        m.core.activate.bias[1] = 1
    elif case == "carry":
        m.core.update = Fresh(m.core.update)
    elif case == "norm":
        m.core.norm = nn.Identity()
    return m.eval()


def run(data, weights, output):
    torch.set_num_threads(2)
    output.mkdir(parents=True)
    test = validation(data)
    for seed in (17, 29, 41):
        m = restore(weights/f"{seed}-full.pt", "full")
        expected = json.loads((weights/f"{seed}-full.json").read_text())["rows"]
        if evaluate(m, test)["rows"] != expected:
            raise ValueError("checkpoint does not reproduce validation output")
        for case in CASES:
            result = evaluate(variant(m, case), test, case)
            name = f"{seed}-{case}"
            (output/f"{name}.json").write_text(json.dumps(result, allow_nan=False))
            print(name, round(result["f1"]*100, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.weights, args.output)
