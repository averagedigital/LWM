"""Online packet routing with conflicting records and two-bit updates."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Adaptive
from core.dynamic import Population
from loops.components import Update

N = 32
CIPHER = torch.randperm(N, generator=torch.Generator().manual_seed(307))
KINDS = ("simple", "full", "controlled", "wide")


def packets(size, depth, stage, seed):
    if min(size, depth) < 1 or stage not in (1, 2, 3, 4):
        raise ValueError("positive size and depth and stage 1..4 required")
    g = torch.Generator().manual_seed(seed)
    frames = depth if stage == 4 else 1
    shape = (frames, size, N)
    start = torch.randint(N, (size,), generator=g)
    # A random cycle avoids short loops on the static graph.
    order = torch.rand(shape, generator=g).argsort(-1)
    target = torch.empty_like(order).scatter_(2, order, order.roll(-1, 2))
    op = torch.randint(4, shape, generator=g)
    source = (torch.arange(N) if stage == 1 else CIPHER).expand(shape)
    version = torch.randint(2, (frames, size), generator=g)
    tag = version[..., None].expand(shape)
    records = torch.stack((source, tag, target, op), -1)
    if stage >= 3:
        # A second cycle with a different stride is also a permutation.
        other = torch.empty_like(order).scatter_(2, order, order.roll(-3, 2))
        wrong = op ^ torch.randint(1, 4, shape, generator=g)
        records = torch.cat((records, torch.stack((source, 1-tag, other, wrong), -1)), 2)
    shuffle = torch.rand(records.shape[:-1], generator=g).argsort(2)
    records = records.gather(2, shuffle[..., None].expand_as(records))
    node, checksum = start, torch.zeros_like(start)
    rows = torch.arange(size)
    path = []
    for t in range(depth):
        checksum ^= op[t % frames, rows, node]
        node = target[t % frames, rows, node]
        path.append(node)
    return (start, records.expand(depth, -1, -1, -1), version.expand(depth, -1),
            torch.stack(path), checksum)


class PacketNet(nn.Module):
    def __init__(self, kind, coupled=False):
        super().__init__()
        self.address = nn.Parameter(torch.zeros(N, N))
        self.trust = nn.Parameter(torch.zeros(()))
        self.input = nn.Linear(5, 16)
        self.fixed = kind in ("simple", "wide")
        if self.fixed:
            # 312 matches the four-slot dense matrix budget before the last step.
            width = 128 if kind == "simple" else 312
            self.block = Update(nn.Linear(32, width), nn.GELU(), nn.Linear(width, 16))
            self.head = nn.Linear(16, 4)
            self.stop = nn.Linear(16, 1)
        elif kind in ("full", "controlled"):
            self.core = Adaptive(16, 4, slots=2)
            self.population = Population(16, 4)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
            if kind == "controlled":
                self.core.update = Update(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16))
                self.core.norm = nn.Identity()
        else:
            raise ValueError(kind)

        self.selector = nn.Linear(16, 1) if coupled else None

    def forward(self, start, records, version, end, known):
        cursor = F.one_hot(start, N).float()
        rows = torch.arange(len(start))[:, None]
        if self.fixed:
            h = cursor.new_zeros(len(start), 16)
        else:
            h = self.core.seed.expand(len(start), -1, -1)
            valid = torch.ones_like(h[..., 0], dtype=torch.bool)
        trust = self.trust
        trace = []
        for t, frame in enumerate(records):
            source, tag, dest, op = frame.unbind(-1)
            if known:
                weights = cursor[rows, source]
            else:
                key = cursor @ self.address
                scores = key[rows, source] + trust*(tag == version[t, :, None])
                weights = (16*scores).softmax(-1)
            cursor = torch.zeros_like(cursor).scatter_add(1, dest, weights)
            value = weights.new_zeros(len(start), 4).scatter_add(1, op, weights)
            signal = version if self.selector is not None else end
            x = self.input(torch.cat((value, signal[t, :, None]), 1))
            if self.fixed:
                h = self.block(x, h)
                center = h
                answer, stop = self.head(h), self.stop(h).squeeze(1)
                slots = active = torch.ones_like(start)
                links = torch.zeros_like(start)
            else:
                slots = valid.sum(1)
                h, updates, edges = self.core.advance(x[:, None], h, False, valid)
                active = updates.sum(1)
                links = (edges*updates[..., None]).sum((1, 2))
                vote = self.core.critic(h).masked_fill(~valid[..., None], -torch.inf).softmax(1)
                center = (vote*h).sum(1)
                spread = (vote*(h-center[:, None]).square()).sum(1)
                answer = self.core.head(center)
                stop = self.core.stop(torch.cat((center, spread), 1))
                stop = stop[:, 1]-stop[:, 0]
                if t+1 < len(records):
                    h, valid, _, _ = self.population(h, valid)
            if self.selector is not None:
                trust = self.selector(center)
            trace.append((answer, cursor, stop, slots, active, links, center))
        names = ("answer", "cursor", "stop", "slots", "updates", "links", "state")
        return {key: torch.stack(col) for key, col in zip(names, zip(*trace))}


def measure(trace, path, checksum):
    hits = trace["cursor"].argmax(-1) == path
    correct = trace["answer"][-1].argmax(-1) == checksum
    early = (trace["stop"][:-1] > 0).any(0)
    halt = ~early & (trace["stop"][-1] > 0)
    results = dict(destination=hits[-1], path=hits.all(0), checksum=correct, early=early,
                   halt=halt, joint=hits[-1] & correct & halt)
    return {k: v.float().mean().item() for k, v in results.items()}


def feedback(batch):
    """Replay the version chosen by the low bit of the accumulated payload."""
    node, records, version, _, _ = batch
    value = torch.zeros_like(node)
    path, values, stops = [], [], []
    rows = torch.arange(len(node))
    for t, frame in enumerate(records):
        stops.append((value == 3) & version[t].bool())
        tag = version[t] ^ (value & 1)
        match = (frame[..., 0] == CIPHER[node, None]) & (frame[..., 1] == tag[:, None])
        node, op = frame[rows, match.long().argmax(1), 2:].unbind(-1)
        value = value ^ op
        path.append(node)
        values.append(value)
    return torch.stack(path), torch.stack(values), torch.stack(stops)


def online(trace, path, values, stops):
    depth, size = path.shape
    rows = torch.arange(size)
    times = torch.arange(depth)[:, None]
    expected = torch.where(stops, times, depth).amin(0)
    actual = torch.where(trace["stop"] > 0, times, depth).amin(0)
    t = expected.clamp_max(depth-1)
    hits = trace["cursor"].argmax(-1) == path
    answer = trace["answer"][t, rows].argmax(-1) == values[t, rows]
    exact = (actual == expected) & answer & hits[t, rows]
    result = dict(joint=exact, halt=actual == expected, early=actual < expected,
                  path=(hits | (times > t)).all(0), checksum=answer, destination=hits[t, rows],
                  terminal_path=hits.all(0), terminal_checksum=trace["answer"][-1].argmax(-1) == values[-1],
                  timeout=expected == depth, rounds=actual.clamp_max(depth-1)+1)
    stats = {k: v.float().mean().item() for k, v in result.items()}
    for name, mask in (("event", expected < depth), ("expiry", expected == depth),
                       ("late", (expected >= 8) & (expected < depth))):
        stats[name+"_n"] = int(mask.sum())
        stats[name+"_hits"] = int(exact[mask].sum())
    return stats


def targets(batch, coupled):
    if coupled:
        return feedback(batch)
    _, _, version, path, checksum = batch
    end = torch.zeros_like(version)
    end[-1] = 1
    return path, checksum[None], end


@torch.no_grad()
def evaluate(model, batch, stage):
    start, records, version, _, _ = batch
    coupled = model.selector is not None
    path, values, end = targets(batch, coupled)
    before = perf_counter()
    trace = model(start, records, version, None if coupled else end, stage == 1)
    elapsed = perf_counter()-before
    if not all(torch.isfinite(x).all() for x in trace.values()):
        raise ValueError("nonfinite trace")
    stats = online(trace, path, values, end) if coupled else measure(trace, path, values[-1])
    for k in ("slots", "updates", "links"):
        stats[k] = trace[k].float().mean().item()
    stats["ms"] = 1000*elapsed/len(start)
    return stats


def run(output, coupled, kinds=KINDS):
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    for seed in (17, 29, 41):
        base = seed*10000 + int(coupled)*1000000
        train = []
        rng = torch.Generator().manual_seed(seed)
        for i in range(640):
            depth = int(torch.randint(1, min(8, 1+i//64)+1, (), generator=rng))
            stage = 4 if coupled else i%4+1
            batch = packets(48, depth, stage, base+i)
            train.append((stage, batch[:3], targets(batch, coupled)))
        for kind in kinds:
            torch.manual_seed(seed)
            m = PacketNet(kind, coupled)
            address = [m.address, m.trust]
            core = [p for p in m.parameters() if all(p is not a for a in address)]
            opt = torch.optim.AdamW([dict(params=address, lr=.02), dict(params=core, lr=.003)])
            for stage, inputs, (path, values, end) in train:
                trace = m(*inputs, None if coupled else end, stage == 1)
                answer = F.cross_entropy(trace["answer"][-1], values[-1])
                route = F.nll_loss(trace["cursor"][-1].clamp_min(1e-12).log(), path[-1])
                stop = F.binary_cross_entropy_with_logits(trace["stop"], end.float())
                loss = answer + route + .25*stop
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            m.eval()
            torch.save(m.state_dict(), output/f"{seed}-{kind}.pt")
            for stage in ((4,) if coupled else range(1, 5)):
                for depth in (8, 16, 24):
                    batch = packets(512, depth, stage, base+stage*1000+depth)
                    row = evaluate(m, batch, stage)
                    name = f"{seed}-{kind}-{stage}-{depth}"
                    (output/f"{name}.json").write_text(json.dumps(row, indent=2))
                    if stage == 4 or depth == 8:
                        print(name, *(round(row[k]*100, 1) for k in
                                      ("path", "checksum", "halt", "joint")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--coupled", action="store_true")
    args = parser.parse_args()
    run(args.output, args.coupled)
