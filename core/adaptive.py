"""Learn routing, updates, hypothesis weighting and stopping from the task loss."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Round(NamedTuple):
    output: torch.Tensor
    branches: torch.Tensor
    stop: torch.Tensor
    active: torch.Tensor
    links: torch.Tensor
    state: torch.Tensor


def choose(logits):
    # Forward uses categorical actions. Backward uses the softmax derivative.
    prob = logits.softmax(-1)[..., 1]
    hard = logits.argmax(-1).to(prob.dtype)
    return hard + (prob - prob.detach())


class Transition(nn.Module):
    def __init__(self, width, slots):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(slots, width)*.2)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.router = nn.Linear(width, width*2)
        self.activate = nn.Linear(width*2, 2)
        self.update = nn.GRUCell(width, width)
        self.norm = nn.LayerNorm(width)

    def advance(self, x, h, compact, valid=None):
        info = self.read(h, x, x, need_weights=False)[0]
        q, k = self.router(h+info).chunk(2, -1)
        score = (q @ k.transpose(1, 2)) / q.size(-1)**.5
        links = choose(torch.stack((-score, score), -1))
        active = choose(self.activate(torch.cat((h, info), -1)))
        if valid is not None:
            links = links * valid[:, None] * valid[:, :, None]
            active = active * valid
        # Every slot remains readable even when its own update is skipped.
        weights = links * score.sigmoid()
        shared = (weights @ h) / (1 + weights.sum(-1, keepdim=True))
        inp = info + shared
        if compact:
            i, j = active.nonzero(as_tuple=True)
            nxt = h.clone()
            if i.numel():
                nxt[i, j] = self.norm(self.update(inp[i, j], h[i, j]))
        else:
            update = self.update(inp.flatten(0, 1), h.flatten(0, 1)).reshape_as(h)
            nxt = h + active.unsqueeze(-1)*(self.norm(update)-h)
        return nxt, active, links


class Adaptive(Transition):
    def __init__(self, width, outputs, slots=16):
        super().__init__(width, slots)
        self.critic = nn.Linear(width, 1)
        self.head = nn.Linear(width, outputs)
        self.stop = nn.Sequential(nn.Linear(width*2, width//2), nn.GELU(), nn.Linear(width//2, 2))

    def step(self, x, h, compact):
        nxt, active, links = self.advance(x, h, compact)
        trust = self.critic(nxt).softmax(1)
        center = (trust*nxt).sum(1)
        spread = (trust*(nxt-center[:, None]).square()).sum(1)
        stop = self.stop(torch.cat((center, spread), -1))
        branches = self.head(nxt)
        return Round((trust*branches).sum(1), branches, stop, active, links, nxt)

    def iterate(self, x, rounds):
        if rounds < 1:
            raise ValueError("positive budget required")
        h = self.seed.expand(len(x), -1, -1)
        for _ in range(rounds):
            result = self.step(x, h, compact=False)
            yield result
            h = result.state

    @torch.inference_mode()
    def predict(self, x, rounds):
        if self.training or rounds < 1:
            raise ValueError("eval mode and positive budget required")
        ids = torch.arange(len(x), device=x.device)
        stats = {k: torch.zeros_like(ids) for k in ("rounds", "updates", "edges", "exhausted")}
        out = x.new_empty(len(x), self.head.out_features)
        h = self.seed.expand(len(x), -1, -1)
        for t in range(1, rounds+1):
            r = self.step(x, h, compact=True)
            out[ids] = r.output
            stats["rounds"][ids] = t
            stats["updates"][ids] += r.active.sum(1).long()
            stats["edges"][ids] += (r.links*r.active[..., None]).sum((1, 2)).long()
            live = (r.stop.argmax(-1) == 0).nonzero().flatten()
            if t == rounds:
                stats["exhausted"][ids[live]] = 1
                break
            if not live.numel():
                break
            ids, x, h = ids[live], x[live], r.state[live]
        return out, stats


def objective(trace, y, price):
    """Expected terminal risk plus normalized work, with mandatory exit at the cap."""
    survival = 1.
    loss = 0.
    for i, r in enumerate(trace):
        if r.output.size(-1) == 1:
            error = (r.output[:, 0]-y).square()
        else:
            error = F.cross_entropy(r.output, y, reduction="none")
        cost = 1 + r.active.mean(1) + (r.links*r.active[..., None]).mean((1, 2))
        halt = r.stop.softmax(-1)[:, 1] if i+1 < len(trace) else 1.
        loss = loss + survival*(halt*error + price*cost)
        survival = survival*(1-halt)
    return loss.mean()
