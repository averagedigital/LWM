"""Compile a chain before receiving its arguments. Only repeat retains the program."""
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("operator", "matrix", "gru", "conditional", "transformer", "repeat")


def programs(n, depth, seed, held):
    if not 1 <= depth <= 64 or (held and depth < 2):
        raise ValueError("invalid program length")
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(6, (n, depth), generator=g)
    forbidden = (ids[:, :-1] == 0) & (ids[:, 1:] == 1)
    ids[:, 1:][forbidden] = 2
    if held:
        pos = torch.randint(depth-1, (n,), generator=g)
        ids[torch.arange(n), pos] = 0
        ids[torch.arange(n), pos+1] = 1
    return ids


def execute(ids, x):
    # Signed one-based coordinate indices. This oracle is used only for labels.
    ops = ids.new_tensor([[2,1,3,4], [1,3,2,4], [1,2,4,3],
                          [-1,2,3,4], [1,-2,3,4], [4,2,3,-1]])
    for index in ops[ids].unbind(1):
        x = x.gather(2, (index.abs()-1)[:,None].expand_as(x))*index.sign()[:,None]
    return x


class Workspace(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        if kind == "conditional":
            self.encoder = nn.Sequential(nn.Linear(64*6, 64), nn.GELU(), nn.Linear(64, 16))
            self.decoder = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 4))
            return
        self.ops = nn.Embedding(6, 16)
        if kind in ("matrix", "repeat"):
            with torch.no_grad():
                self.ops.weight.copy_(torch.eye(4).flatten().expand(6, -1))
            return
        self.decode = nn.Linear(16, 16)
        if kind == "operator":
            self.left = nn.Linear(16, 96, bias=False)
            self.right = nn.Linear(16, 96, bias=False)
            self.combine = nn.Linear(96, 16, bias=False)
        elif kind == "gru":
            self.encoder = nn.GRU(16, 16, batch_first=True)
        else:
            self.encoder = nn.TransformerEncoderLayer(16, 2, 64, dropout=0., batch_first=True)
            self.read = nn.MultiheadAttention(16, 2, batch_first=True)
            self.query = nn.Linear(4, 16)
            phase = torch.arange(64)[:,None] * 10000.**(-torch.arange(8)/8)
            self.register_buffer("position", torch.cat((phase.sin(), phase.cos()), 1))

    def compose(self, a, b):
        if self.kind == "matrix":
            return (a.unflatten(-1, (4,4)) @ b.unflatten(-1, (4,4))).flatten(-2)
        return self.combine(self.left(a)*self.right(b))

    def prepare(self, ids):
        if self.kind == "repeat":
            return ids
        if self.kind == "conditional":
            return self.encoder(F.pad(F.one_hot(ids, 6).float().flatten(1), (0, (64-ids.size(1))*6)))
        h = self.ops(ids)
        if self.kind == "gru":
            return self.encoder(h)[1][0]
        if self.kind == "transformer":
            return self.encoder(h+self.position[:ids.size(1)])
        while h.size(1) > 1:
            pairs = self.compose(h[:, :-1:2], h[:, 1::2])
            h = torch.cat((pairs, h[:, -1:]), 1) if h.size(1)%2 else pairs
        return h[:, 0]

    def answer(self, slot, x):
        if self.kind == "repeat":
            for op in self.ops(slot).unbind(1):
                x = x @ op.unflatten(-1, (4,4))
            return x
        if self.kind == "conditional":
            return self.decoder(torch.cat((slot[:,None].expand(-1, x.size(1), -1), x), -1))
        if self.kind == "transformer":
            q = self.query(x)
            h = self.read(q, slot, slot, need_weights=False)[0]
            return (x.unsqueeze(-2) @ self.decode(h).unflatten(-1, (4,4))).squeeze(-2)
        weights = slot if self.kind == "matrix" else self.decode(slot)
        return x @ weights.unflatten(-1, (4,4))
