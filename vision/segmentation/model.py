"""Species, breed and foreground readouts with separate learned stopping times."""
import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from core.dynamic import Population


class Pets(nn.Module):
    def __init__(self, *, fixed=False):
        super().__init__()
        self.fixed = fixed
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.GELU())
        self.core = Transition(64, 4)
        self.population = Population(64, 16)
        self.tasks = nn.Parameter(torch.randn(3, 64)*.2)
        self.vote = nn.Linear(64, 3)
        self.stop = nn.ModuleList(nn.Linear(64, 1) for _ in range(3))
        self.head = nn.ModuleList(nn.Linear(64, n) for n in (2, 37, 64))

    def start(self, x, rounds):
        if rounds < 1 or len(x) == 0:
            raise ValueError("nonempty batch and positive budget required")
        pixels = self.encoder(x).flatten(2).transpose(1, 2)
        h = self.core.seed.expand(len(x), -1, -1)
        return pixels, h, torch.ones_like(h[..., 0], dtype=torch.bool)

    def advance(self, pixels, h, valid, pending, *, dense=False):
        evidence = pixels + (pending.float() @ self.tasks)[:, None]
        h, _, _ = self.core.advance(evidence, h, not (self.training or dense), valid)
        votes = self.vote(h).masked_fill(~valid[..., None], -torch.inf).softmax(1)
        return h, votes.transpose(1, 2) @ h

    def decode(self, i, state, pixels):
        z = self.head[i](state)
        if i != 2:
            return z
        mask = (pixels @ z[..., None]).reshape(-1, 1, 16, 16)
        return F.interpolate(mask, size=64, mode="bilinear", align_corners=False)[:, 0]

    def errors(self, context, pixels, targets):
        errors = []
        for i in range(3):
            z = self.decode(i, context[:, i], pixels)
            y = targets[i]
            if i == 2:
                error = F.binary_cross_entropy_with_logits(z, y.float().clamp_min(0), reduction="none")
                error = (error*(y >= 0)).sum((1, 2))/(y >= 0).sum((1, 2)).clamp_min(1)
            else:
                error = F.cross_entropy(z, y, reduction="none")
            errors.append(error)
        return torch.stack(errors, 1)

    def loss(self, x, targets, rounds, price):
        pixels, h, valid = self.start(x, rounds)
        survival = x.new_ones(len(x), 3)
        loss = 0.
        for t in range(rounds):
            h, context = self.advance(pixels, h, valid, survival)
            errors = self.errors(context, pixels, targets)
            probs = [stop(context[:, i]).sigmoid() for i, stop in enumerate(self.stop)]
            halt = torch.cat(probs, 1) if t+1 < rounds else 1.
            cost = 1 + valid.sum(1, keepdim=True)/self.population.capacity
            loss = loss + (survival*(halt*errors + price*cost)).mean()
            if t+1 < rounds:
                survival = survival*(1-halt)
                if not self.fixed:
                    h, valid, _, _ = self.population(h, valid)
        return loss

    @torch.inference_mode()
    def predict(self, x, rounds):
        if self.training:
            raise ValueError("eval mode required")
        pixels, h, valid = self.start(x, rounds)
        ids = torch.arange(len(x), device=x.device)
        outputs = [x.new_empty(len(x), *shape) for shape in [(2,), (37,), (64, 64)]]
        steps = ids.new_zeros(len(x), 3)
        forced = torch.zeros_like(steps, dtype=torch.bool)
        births, merges = torch.zeros_like(ids), torch.zeros_like(ids)
        for t in range(1, rounds+1):
            pending = steps[ids] == 0
            h, context = self.advance(pixels, h, valid, pending)
            for i, stop in enumerate(self.stop):
                rows = pending[:, i].nonzero().flatten()
                if not rows.numel():
                    continue
                ready = stop(context[rows, i])[:, 0] > 0
                if t == rounds:
                    forced[ids[rows], i] = ~ready
                else:
                    rows = rows[ready]
                if rows.numel():
                    outputs[i][ids[rows]] = self.decode(i, context[rows, i], pixels[rows])
                    steps[ids[rows], i] = t
            live = (steps[ids] == 0).any(1)
            if not live.any():
                break
            ids, pixels = ids[live], pixels[live]
            h, valid = h[live], valid[live]
            if self.fixed:
                continue
            h, valid, add, sub = self.population(h, valid)
            births[ids] += add
            merges[ids] += sub
        return outputs, dict(steps=steps, forced=forced, births=births, merges=merges)
