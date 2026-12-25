"""Follow sets of routes through a stream of locally named branching graphs."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Adaptive, choose
from core.dynamic import Population
from loops.components import Update

N = 16
SEEDS = (17, 29, 41)


def examples(size, depth, stage, seed, colors=None):
    if min(size, depth) < 1 or stage not in range(5, 11):
        raise ValueError("positive dimensions and stage 5..10 required")
    g = torch.Generator().manual_seed(seed)
    alias = torch.rand(size, N, generator=g).argsort(1)
    names = torch.rand(size, N, generator=g).argsort(1)
    pairs = torch.stack((names, alias.gather(1, names)), -1)
    starts = torch.rand(size, N, generator=g).argsort(1)
    if stage == 10:
        if colors is None:
            colors = torch.randint(4, (size,), generator=g)
        start = groups(colors)
    else:
        start = (starts < (1 if stage == 5 else 4)).float()
    # Sources report 0..4 correct calibration examples. Only one is reliable.
    sources = 3 if stage >= 8 else 1
    quality = torch.randint(4, (size, sources), generator=g)
    reliable = torch.randint(sources, (size,), generator=g)
    rows = torch.arange(size)
    quality[rows, reliable] = 4
    shape = (depth, size, N)
    first = (torch.rand(shape, generator=g).argsort(-1) if stage < 7
             else torch.randint(N, shape, generator=g))
    second = (first+torch.randint(1, N, shape, generator=g)) % N
    fork = torch.rand(shape, generator=g) < (.22 if stage >= 7 else 0.)
    primary = torch.stack((first, second.masked_fill(~fork, N)), -1)
    records = primary[:, :, None].repeat(1, 1, sources, 1, 1)
    if sources > 1:
        offset = torch.randint(1, N, (depth, size, sources, N, 1), generator=g)
        offset[:, rows, reliable] = 0
        records = torch.where(records == N, records, (records+offset) % N)
    hidden = torch.rand(shape, generator=g) < (.55 if stage >= 9 else 0.)
    active = start
    truth = []
    for frame in primary:
        dest = frame[rows[:, None], alias].flatten(1)
        hits = active.new_zeros(size, N+1).scatter_add(1, dest, active.repeat_interleave(2, 1))
        active = hits[:, :N].clamp_max(1)
        truth.append(active)
    return start, pairs, quality, records, hidden, torch.stack(truth)


def groups(colors):
    return (torch.arange(N)[None] % 4 == colors[:, None]).float()


class Branches(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.reliability = nn.Parameter(torch.tensor(1.))
        self.request = nn.Linear(1, 1)
        with torch.no_grad():
            self.request.bias.fill_(1)
        self.head = nn.Linear(32, N)
        if kind == "wide":
            self.block = Update(nn.Linear(64, 640), nn.GELU(), nn.Linear(640, 32))
        elif kind in ("fixed", "dynamic"):
            self.core = Adaptive(32, N, slots=2)
            self.population = Population(32, 6)
            self.embed = nn.Linear(N, 32)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
            self.head = self.core.head
        else:
            raise ValueError(kind)

    def forward(self, start, pairs, quality, records, hidden, policy="learned"):
        if policy not in ("learned", "none", "all"):
            raise ValueError(policy)
        active = start
        canonical, alias = pairs.unbind(-1)
        trust = (quality*self.reliability).softmax(-1)
        h = start.new_zeros(len(start), 32) if self.kind == "wide" else self.core.seed.expand(len(start), -1, -1)
        valid = torch.ones(len(start), 2, dtype=torch.bool)
        trace = []
        for t, frame in enumerate(records):
            # Join the supplied example pairs. No global alias table survives a step.
            mass = torch.zeros_like(active).scatter(1, alias, active.gather(1, canonical))
            if policy == "learned":
                logits = self.request(mass[..., None]).squeeze(-1)
                ask = choose(torch.stack((torch.zeros_like(logits), logits), -1))*hidden[t]
            else:
                ask = hidden[t].float()*(policy == "all")
            visible = mass*(~hidden[t]+ask)
            weights = (visible[:, None]*trust[..., None]).flatten(1)
            dest = frame.flatten(1, 2).transpose(1, 2)
            evidence = start.new_zeros(len(start), 2, N+1)
            evidence.scatter_add_(2, dest, weights[:, None].expand_as(dest))
            evidence = evidence[..., :N]
            births = merges = start.new_zeros(len(start))
            if self.kind == "wide":
                h = self.block(evidence.flatten(1), h)
                center = h
                slots = torch.ones_like(births)
            else:
                slots = valid.sum(1)
                h, _, _ = self.core.advance(self.embed(evidence), h, False, valid)
                vote = self.core.critic(h).masked_fill(~valid[..., None], -torch.inf).softmax(1)
                center = (vote*h).sum(1)
                if self.kind == "dynamic" and t+1 < len(records):
                    h, valid, births, merges = self.population(h, valid)
            z = self.head(center)
            active = choose(torch.stack((torch.zeros_like(z), z), -1))
            trace.append((z, slots, ask, births, merges))
        return {key: torch.stack(col) for key, col in
                zip(("logits", "slots", "requests", "births", "merges"), zip(*trace))}


def score(trace, truth):
    pred = trace["logits"] > 0
    exact = (pred == truth.bool()).all(-1)
    f1 = 2*(pred[-1]*truth[-1]).sum(1)/(pred[-1]+truth[-1]).sum(1)
    return dict(exact=exact[-1].float().mean().item(), path=exact.all(0).float().mean().item(),
                f1=f1.mean().item(), slots=trace["slots"].float().mean().item(),
                requests=trace["requests"].sum(-1).mean().item(),
                births=trace["births"].float().sum(0).mean().item(),
                merges=trace["merges"].float().sum(0).mean().item())


@torch.no_grad()
def evaluate(model, batch, start=None, policy="learned"):
    original, pairs, quality, records, hidden, truth = batch
    if start is None:
        start = original
    trace = model(start, pairs, quality, records, hidden, policy)
    result = score(trace, truth)
    result["input"] = (start == original).all(1).float().mean().item()
    width = torch.cat((original[None], truth[:-1])).sum(-1)
    result["width"] = width.mean().item()
    for name, mask in (("few", width <= 3), ("many", width >= 6)):
        if mask.any():
            result[name] = trace["slots"][mask].float().mean().item()
    return result


@torch.no_grad()
def prompts(folder, seed):
    from baseline import load
    from loops.binding import Binder, dataset
    from transfer.motion import questions
    from vision.data import read

    data = Path("runs/multimodal")
    model = load(Path("baseline/weights"), seed).eval()
    binder = Binder("gru")
    binder.load_state_dict(torch.load(folder/f"{seed}-one.pt", weights_only=True))
    images = read(data/"mnist", "t10k", 10000)[0]
    unused = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed+1000))[480:]
    q, order, tracks, marks, colors = dataset(model, images[unused], questions(data/"questions", seed)[1],
                                             128, seed+3000)
    z, _ = binder.eval()(q, order, tracks, marks, 1)
    return colors, groups(z[:, 0].argmax(-1))


def run(output, binding):
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    for seed in SEEDS:
        colors, observed = prompts(binding, seed)
        base = seed*100000
        for kind in ("wide", "fixed", "dynamic"):
            torch.manual_seed(seed)
            m = Branches(kind)
            opt = torch.optim.AdamW([dict(params=[m.request.weight, m.request.bias, m.reliability], lr=.025),
                                     dict(params=[v for k, v in m.named_parameters()
                                                  if not k.startswith(("request.", "reliability"))], lr=.003)])
            for i in range(800):
                depth = 1+i%min(4, 1+i//100)
                batch = examples(64, depth, 5+i%5, base+i)
                trace = m(*batch[:-1])
                loss = F.binary_cross_entropy_with_logits(trace["logits"], batch[-1])
                loss = loss + .08*trace["requests"].mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            m.eval()
            torch.save(m.state_dict(), output/f"{seed}-{kind}.pt")
            for stage in range(5, 11):
                for depth in (4, 8, 16):
                    batch = examples(512, depth, stage, base+1000*stage+depth, colors)
                    start = observed if stage == 10 else None
                    row = evaluate(m, batch, start)
                    if stage >= 9:
                        for policy in ("all", "none"):
                            row[policy] = evaluate(m, batch, start, policy)
                    if stage == 10:
                        row["oracle"] = evaluate(m, batch)
                    name = f"{seed}-{kind}-{stage}-{depth}"
                    (output/f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
                    if depth == 8:
                        print(name, *(round(row[k], 3) for k in ("exact", "f1", "slots", "requests")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("binding", type=Path)
    args = parser.parse_args()
    run(args.output, args.binding)
