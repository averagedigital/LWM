"""Shared-depth graph models. Each yields initial logits and one result per round."""
import torch
from torch import nn
from torch.nn import functional as F

from v3.models import Workspace


def addresses(net, x):
    ids = net.address(x[..., :96].reshape(*x.shape[:2], 3, 32))
    key, left, right = F.normalize(ids, dim=-1).unbind(2)
    return key, torch.cat((left, right), 1)


def messages(edges, probs):
    return torch.cat((edges @ probs).chunk(2, 1), -1)


class Loop(Workspace):
    def __init__(self, hybrid):
        nn.Module.__init__(self)
        self.hybrid = hybrid
        if hybrid:
            self.address = nn.Linear(32, 128, bias=False)
            self.sharpness = nn.Parameter(torch.tensor(32.))
            self.message = nn.Linear(6, 352)
        self.embed = nn.Linear(7 if hybrid else 103, 352)
        self.block = nn.TransformerEncoderLayer(352, 4, 704, dropout=0., batch_first=True)
        self.read = nn.Linear(352, 3)

    def iterate(self, x, depth):
        if self.hybrid:
            k, q = addresses(self, x)
            edges = ((q @ k.transpose(1, 2)) * self.sharpness).softmax(-1)
        initial = self.embed(x[..., 96:] if self.hybrid else x)
        state = initial
        out = self.read(state)
        yield out, None
        for _ in range(depth):
            inp = initial + (self.message(messages(edges, out.softmax(-1))) if self.hybrid else state)
            state = self.block(inp)
            out = self.read(state)
            yield out, None


class Dynamic(Workspace):
    def __init__(self):
        super().__init__(adaptive=False, anchored=True)
        self.shift = nn.Linear(3, 256, bias=False)
        nn.init.normal_(self.shift.weight, std=.005)

    def routes(self, x, probs):
        k, q = addresses(self, x)
        delta = torch.cat(self.shift(probs).chunk(2, -1), 1)
        return ((F.normalize(q + delta, dim=-1) @ k.transpose(1, 2)) * self.sharpness).softmax(-1)

    def iterate(self, x, depth):
        initial = self.op(x[..., 96:])
        out = self.read(initial)
        yield out, None
        for _ in range(depth):
            p = out.softmax(-1)
            msg = messages(self.routes(x, p), p)
            h = self.update(self.message(msg).flatten(0, 1), initial.flatten(0, 1))
            out = self.read(h.view_as(initial))
            yield out, None


def build(kind):
    if kind == "v4":
        return Workspace(adaptive=False, anchored=True)
    if kind in ("loop", "hybrid"):
        return Loop(kind == "hybrid")
    if kind == "dynamic":
        return Dynamic()
    if kind == "controller":
        from loops.controller import Controller
        return Controller(Dynamic())
    raise ValueError(kind)
