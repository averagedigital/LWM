"""Processor controls with a common local message interface and binary head."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from core.adaptive import Transition
from core.dynamic import Population
from loops.reasoning import D, SEEDS, STEPS, examples, evaluate, train

KINDS = ("loop", "perceiver", "operators", "fixed", "routed", "population", "both", "split", "merge")


class Processor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.init = nn.Linear(7, D)
        self.head = nn.Linear(D, 2)
        self.message = nn.Linear(7+3*D, D)
        if kind == "operators":
            self.router = nn.Linear(D, 4)
            self.rules = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, 4*D))
            return
        if kind in ("loop", "perceiver"):
            self.layer = nn.TransformerEncoderLayer(D, 2, 32, dropout=0., batch_first=True)
            if kind == "loop":
                return
            self.seed = nn.Parameter(torch.randn(4, D)*.2)
            self.read = nn.MultiheadAttention(D, 2, batch_first=True)
        else:
            self.core = Transition(D, 4)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
                if kind in ("fixed", "population"):
                    self.core.router.requires_grad_(False)
                    self.core.router.weight.zero_()
                    self.core.router.bias.zero_()
        self.write = nn.MultiheadAttention(D, 2, batch_first=True)
        if kind in ("both", "population", "split", "merge"):
            action = kind if kind in ("split", "merge") else "both"
            self.pop = Population(D, 8, actions=action)

    def forward(self, x, e, steps, horizon):
        if steps != horizon:
            raise ValueError("processor comparison requires full gradients")
        h = self.init(x)
        rows = torch.arange(len(x), device=x.device)[:, None, None]
        if self.kind not in ("operators", "loop"):
            slots = (self.seed if self.kind == "perceiver" else self.core.seed).expand(len(x), -1, -1)
            valid = torch.ones_like(slots[..., 0], dtype=torch.bool)
        states = []
        for i in range(steps):
            msg = self.message(torch.cat((x, h[rows, e].flatten(2), h), -1))
            if self.kind == "loop":
                h = self.layer(msg)
            elif self.kind == "operators":
                weights = self.router(msg).softmax(-1)
                h = (self.rules(msg).unflatten(-1, (4, D))*weights[..., None]).sum(-2).tanh()
            else:
                if self.kind == "perceiver":
                    slots = self.layer(slots+self.read(slots, msg, msg, need_weights=False)[0])
                else:
                    slots = self.core.advance(msg, slots, False, valid)[0]
                h = self.write(msg, slots, slots, key_padding_mask=~valid, need_weights=False)[0].tanh()
                if hasattr(self, "pop") and i+1 < steps:
                    slots, valid, _, _ = self.pop(slots, valid)
            states.append(h)
        return self.head(torch.stack(states)), states


def run(output, supervision):
    if supervision not in ("final", "adaptive"):
        raise ValueError("invalid supervision")
    output.mkdir(parents=True)
    for seed in SEEDS:
        batches = [examples(96, 8, seed*10000+i, device="cuda") for i in range(STEPS)]
        test = examples(2000, 8, 90008, device="cuda")
        longer = examples(500, 16, 90016, device="cuda")
        for kind in KINDS:
            torch.manual_seed(seed)
            m = Processor(kind).cuda()
            stats = train(m, batches, supervision, 8)
            m.eval()
            stats["short"] = evaluate(m, test, 8)
            stats["long"] = evaluate(m, longer, 16)
            stats["trainable"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
            tag = f"{seed}-{kind}"
            (output/f"{tag}.json").write_text(json.dumps(stats, allow_nan=False))
            torch.save(m.state_dict(), output/f"{tag}.pt")
            print(tag, stats["seconds"], stats["short"]["query"][-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    parser.add_argument("--supervision", choices=("final", "adaptive"), default="final")
    run(**vars(parser.parse_args()))
