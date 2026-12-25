"""Recurrent computation on shuffled programs with explicit parent references."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from v3.data import batch, irregular

D = 16
SEEDS = (17, 29, 41)
STEPS = 300


def unpack(x):
    keys, refs, op = x.split((32, 64, 7), -1)
    n = x.size(1)
    links = (refs.reshape(len(x), 2*n, 32) @ keys.transpose(1, 2)).argmax(-1)
    return op, links.view(len(x), n, 2)


def examples(size, depth, seed, task=None, device="cpu"):
    x, trace, q = batch(size, depth, seed, task=task)
    level = (trace == 2).sum(0)
    return tuple(v.to(device) for v in (*unpack(x), trace[-1], q, level))


def weights(mode, level, q, steps, progress):
    t = torch.arange(1, steps+1, device=q.device)[:, None, None]
    last = (t == steps).expand(steps, *level.shape)
    available = (level <= t) | last
    if mode == "final":
        return last.float()
    if mode == "dense":
        return torch.ones_like(available, dtype=torch.float)
    if mode == "adaptive":
        return available.float()
    if mode == "random":
        rank = torch.rand(available.shape, device=q.device).argsort(-1)
        return (rank < available.sum(-1, keepdim=True)).float()
    if mode in ("query", "fade"):
        target = last & (torch.arange(level.size(1), device=q.device) == q[:, None])
        if mode == "query":
            return target.float()
        return torch.lerp(available.float(), target.float(), min(1., max(0., 4*progress-2)))
    raise ValueError(mode)


class Block(nn.Module):
    def __init__(self, kind="plain"):
        super().__init__()
        self.kind = kind
        self.init = nn.Linear(7, D)
        self.head = nn.Linear(D, 2)
        self.block = nn.Sequential(nn.Linear(7+3*D, 32), nn.GELU(), nn.Linear(32, D))
        if kind == "gate":
            self.gate = nn.Linear(2*D, 1)
        if kind in ("post", "pre", "message"):
            self.norm = nn.LayerNorm(D)
        if kind == "rms":
            self.norm = nn.RMSNorm(D)

    def update(self, x, e, h, past):
        state = self.norm(h) if self.kind in ("pre", "rms") else h
        msg = state[torch.arange(len(x), device=x.device)[:, None, None], e]
        if self.kind == "message":
            msg = self.norm(msg)
        if self.kind == "history":
            state = (state+torch.stack(past).mean(0))*.5
        raw = self.block(torch.cat((x, msg.flatten(2), state), -1))
        proposal = raw.tanh()
        if self.kind == "gate":
            return torch.lerp(h, proposal, self.gate(torch.cat((h, proposal), -1)).sigmoid())
        if self.kind == "post":
            return self.norm(proposal)
        if self.kind == "residual":
            return h+.25*proposal
        return proposal

    def forward(self, x, e, steps, horizon):
        if min(steps, horizon) < 1:
            raise ValueError("positive depth and gradient horizon required")
        init = self.init(x)
        h = init
        past, states = [], []
        for i in range(steps):
            if i and (steps-i) % horizon == 0:
                h = h.detach()
                past = [v.detach() for v in past]
            past.append(h)
            h = self.update(x, e, h, past)
            states.append(h)
        latents = torch.stack(states)
        return self.head(latents+init if self.kind == "skip" else latents), states


def objective(z, y, w):
    ce = F.cross_entropy(z.reshape(-1, 2), y.expand(len(z), -1, -1).reshape(-1), reduction="none")
    return (ce.view_as(w)*w).sum()/w.sum()


def train(model, batches, mode, horizon, steps=8):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = random.Random(773)
    model.train()
    start = perf_counter()
    total = 0
    for i, (x, e, y, q, level) in enumerate(batches):
        count = steps or rng.randint(2, 16)
        total += count
        z, _ = model(x, e, count, horizon)
        w = weights(mode, level, q, count, i/max(1, len(batches)-1))
        loss = objective(z, y, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    return dict(seconds=perf_counter()-start, rounds=total, params=sum(p.numel() for p in model.parameters()))


def diagnostics(model, data):
    x, e, y, q, level = data
    z, states = model(x, e, 8, 8)
    loss = objective(z, y, weights("query", level, q, 8, 1))
    gradients = torch.autograd.grad(loss, states)
    norms = lambda a: a.detach().norm(dim=-1).mean().item()
    prev = [model.init(x), *states[:-1]]
    return dict(norm=list(map(norms, states)), grad=list(map(norms, gradients)),
                relative=[norms(a-b)/max(norms(b), 1e-8) for a, b in zip(states, prev)])


@torch.no_grad()
def evaluate(model, data, steps=64):
    x, e, y, q, _ = data
    z, states = model(x, e, steps, steps)
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite evaluation")
    correct = z.argmax(-1) == y
    hits = correct[:, torch.arange(len(q), device=q.device), q]
    return dict(query=hits.float().mean(1).tolist(), exact=correct.all(-1).float().mean(1).tolist(),
                repairs=((~hits[:-1]) & hits[1:]).sum(1).tolist(),
                breaks=(hits[:-1] & ~hits[1:]).sum(1).tolist(), hits8=hits[min(7, steps-1)].int().tolist(),
                ever=hits.any(0).float().mean().item(), last_norm=states[-1].norm(dim=-1).mean().item())


def confirm(seed, device, updates=STEPS):
    batches = [examples(96, 8, seed*10000+i, device=device) for i in range(updates)]
    tests = {str(d): examples(1000 if d == 8 else 400, d, 320000+d, device=device)
             for d in (8, 16, 64)}
    results = {}
    for mode, horizon in (("final", 8), ("adaptive", 2)):
        torch.manual_seed(seed)
        model = Block().to(device)
        stats = train(model, batches, mode, horizon)
        stats["scores"] = {k: evaluate(model.eval(), data, int(k)) for k, data in tests.items()}
        results[mode] = stats
    return results


def suite(output):
    output.mkdir(parents=True)
    cases = [("plain", mode, h, 8) for mode in ("final", "dense", "adaptive", "fade", "random")
             for h in (1, 2, 4, 8)]
    cases += [("plain", "final", h, 0) for h in (4, 8)]
    cases += [("plain", "query", 8, 8), ("plain", "final", 1, 1)]
    cases += [(k, "final", 8, 8) for k in ("residual", "gate", "post", "pre", "rms", "message", "history", "skip")]
    for seed in SEEDS:
        batches = [examples(96, 8, seed*10000+i, device="cuda") for i in range(STEPS)]
        held = examples(1000, 8, 80001, device="cuda")
        tests = {str(d): examples(2000 if d == 8 else 500, d, 90000+d, device="cuda")
                 for d in (4, 8, 16, 32, 64)}
        x, y, q, level = irregular(1000, 24, 60501)
        tests["irregular"] = tuple(v.cuda() for v in (*unpack(x), y, q, level))
        for kind, mode, horizon, depth in cases:
            tag = f"{seed}-{kind}-{mode}-{horizon}-{depth}"
            torch.manual_seed(seed)
            m = Block(kind).cuda()
            stats = train(m, batches, mode, horizon, depth)
            m.eval()
            stats["held"] = evaluate(m, held, 8)["query"][-1]
            stats["trace"] = diagnostics(m, held)
            stats["tests"] = {k: evaluate(m, v) for k,v in tests.items()}
            torch.save(m.state_dict(), output/f"{tag}.pt")
            (output/f"{tag}.json").write_text(json.dumps(stats, allow_nan=False))
            print(tag, round(stats["seconds"], 2), stats["held"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.confirm:
        args.output.mkdir(parents=True)
        for seed in range(51, 56):
            for mode, stats in confirm(seed, "cuda").items():
                (args.output/f"{seed}-{mode}.json").write_text(json.dumps(stats, allow_nan=False))
    else:
        suite(args.output)
