"""Depth controls with explicit graph references and latent messages."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from v3.data import TASKS, batch

MODES = ("shared", "untied", "wide", "global", "transition")
N = 18
D = 16
INPUT = 7+2*D
GLOBAL = N*(7+2*N)
BUDGET = N*(7*D+8*32*(INPUT+D)+D*2)
WIDTH = round(BUDGET/(GLOBAL+2*N))


def data(size, seed, depth=8):
    x, trace, query = batch(size, depth, seed)
    nodes = x.size(1)
    key, refs, op = x.split((32, 64, 7), -1)
    edges = (refs.reshape(size, 2*nodes, 32) @ key.transpose(1, 2)).argmax(-1)
    return op, edges.view(size, nodes, 2), trace[-1], query


def macs(mode):
    # Shared preprocessing matches two 32-dimensional keys per node.
    lookup = N*2*N*32
    if mode == "transition":
        # Projection, attention, routing, binary gate, GRU and final readout.
        d = 8
        step = (7+3*d)*30 + 12*d*d + 8*d
        return lookup + N*(7*d+8*step+2*d)
    return lookup + (WIDTH*(GLOBAL+2*N) if mode == "global" else BUDGET)


class Chain(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        if mode == "global":
            self.net = nn.Sequential(nn.Linear(GLOBAL, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2*N))
            return
        if mode == "transition":
            self.init = nn.Linear(7, 8)
            self.read = nn.Linear(8, 2)
            self.project = nn.Sequential(nn.Linear(23, 30), nn.GELU(), nn.Linear(30, 8))
            self.core = Transition(8, 1)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
            return
        self.init = nn.Linear(7, D)
        self.read = nn.Linear(D, 2)
        width = 256 if mode == "wide" else 32
        block = nn.Sequential(nn.Linear(INPUT, width), nn.GELU(), nn.Linear(width, D))
        self.blocks = nn.ModuleList([block]+[deepcopy(block) for _ in range(7 if mode == "untied" else 0)])

    def forward(self, op, edges, depth=8, *, terminal=False):
        if depth < 1 or (self.mode == "untied" and depth > 8):
            raise ValueError("unsupported depth")
        if self.mode == "global":
            adjacency = F.one_hot(edges, N).flatten(2).float()
            out = self.net(torch.cat((op, adjacency), -1).flatten(1)).view(-1, N, 2)
            return out if terminal else out[:, None]
        h = self.init(op)
        states = []
        rows = torch.arange(len(op))[:, None, None]
        for i in range(1 if self.mode == "wide" else depth):
            neighbors = h[rows, edges].flatten(2)
            evidence = torch.cat((op, neighbors), -1)
            if self.mode == "transition":
                state = h.reshape(-1, 1, 8)
                msg = self.project(evidence).reshape_as(state)
                h = self.core.advance(msg, state, False)[0].view_as(h)
            else:
                h = self.blocks[i if self.mode == "untied" else 0](evidence)
            if not terminal:
                states.append(h)
        return self.read(h if terminal else torch.stack(states, 1))


@torch.inference_mode()
def evaluate(model, test):
    op, edges, labels, query = test
    rows = torch.arange(len(op))
    logits = model(op, edges)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite graph predictions")
    correct = logits.argmax(-1) == labels[:, None]
    hits = correct[rows, :, query].float()
    times = []
    for _ in range(11):
        start = perf_counter()
        model(op[:128], edges[:128], terminal=True)
        times.append((perf_counter()-start)*1000)
    return dict(query=hits.mean(0).tolist(), exact=correct.all(-1).float().mean(0).tolist(),
                by_task={name: hits[i::len(TASKS)].mean(0).tolist() for i, name in enumerate(TASKS)},
                ms128=median(times[1:]), params=sum(p.numel() for p in model.parameters()),
                macs=macs(model.mode))


@torch.inference_mode()
def extrapolate(model, seed):
    rows = {}
    for depth in (*range(1, 9), 12, 16):
        op, edges, labels, query = data(500, seed*10000+9000+depth, depth)
        z = model(op, edges, max(8, depth+4))
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite extrapolation")
        ids = torch.arange(len(op))
        correct = z[ids, :, query].argmax(-1) == labels[ids, query, None]
        rows[depth] = correct.float().mean(0).tolist()
    return rows


def run(output, modes=MODES, build=Chain):
    output.mkdir(parents=True)
    for seed in (17, 29, 41):
        train = [data(50, seed*10000+i) for i in range(400)]
        test = data(2000, seed*10000+9999)
        for mode in modes:
            torch.manual_seed(seed)
            m = build(mode)
            opt = torch.optim.AdamW(m.parameters(), lr=.003)
            for op, edges, labels, _ in train:
                z = m(op, edges, terminal=True)
                loss = F.cross_entropy(z.flatten(0, 1), labels.flatten())
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite graph loss")
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt.step()
            row = evaluate(m.eval(), test)
            row["trainable"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
            if mode in ("transition", "shared"):
                row["extrapolation"] = extrapolate(m, seed)
            (output/f"{seed}-{mode}.json").write_text(json.dumps(row, allow_nan=False))
            torch.save(m.state_dict(), output/f"{seed}-{mode}.pt")
            print(seed, mode, row["query"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.output)
