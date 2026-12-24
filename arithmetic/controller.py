"""Discrete routing for eight decimal columns, least significant first."""
import torch
from torch import nn
from torch.nn import functional as F
from arithmetic.lwm import digits


def targets(x):
    columns = digits(x, 8).sum(1)
    incoming = torch.arange(8, device=x.device) > 0
    low = columns // 10
    high = (columns + incoming) // 10
    action = torch.where(low == high, low, 2)
    source = (torch.arange(8, device=x.device) - 1) % 9
    return action, source, digits(x.sum(1), 9)


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("classes", torch.arange(10))
        self.register_buffer("boundary", (torch.arange(8) == 0).float())
        self.encoder = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 32))
        self.policy = nn.Linear(33, 3)
        self.links = nn.Parameter(torch.zeros(8, 9))
        self.decoder = nn.Sequential(nn.Linear(33, 64), nn.GELU(), nn.Linear(64, 10))

    def encode(self, x):
        pairs = digits(x, 8).transpose(1, 2)
        h = self.encoder((pairs[..., None] == self.classes).float().flatten(2))
        edge = self.boundary.expand(len(x), -1)
        return h, self.policy(torch.cat((h, edge[..., None]), -1))

    def read(self, h, incoming):
        return self.decoder(torch.cat((h, incoming[..., None].float()), -1))

    def loss(self, x):
        action, source, answer = targets(x)
        h, policy = self.encode(x)
        # Teacher forcing supplies the actual carry into each column during training only.
        powers = 10 ** torch.arange(8, device=x.device)
        incoming = (x[..., None] % powers).sum(1) // powers
        return (F.cross_entropy(policy.flatten(0, 1), action.flatten())
                + F.cross_entropy(self.links, source)
                + F.cross_entropy(self.read(h, incoming).flatten(0, 1), answer[:, :8].flatten()))

    def answer_loss(self, x):
        h, policy = self.encode(x)
        y = digits(x.sum(1), 9)
        links = self.links.softmax(-1).T
        _, one, ask = policy.softmax(-1).unbind(-1)
        carry = one
        for _ in range(7):
            incoming = F.pad(carry, (0, 1)) @ links
            carry = one + ask * incoming
        incoming = F.pad(carry, (0, 1)) @ links
        # Marginalize both possible messages instead of passing a continuous shortcut.
        p0 = self.read(h, torch.zeros_like(one)).softmax(-1)
        p1 = self.read(h, torch.ones_like(one)).softmax(-1)
        prob = torch.lerp(p0, p1, incoming[..., None])
        digit_loss = F.nll_loss(prob.clamp_min(1e-9).log().transpose(1, 2), y[:, :8])
        overflow = F.binary_cross_entropy(carry[:, -1].clamp(0, 1), y[:, -1].float())
        return digit_loss + overflow / 8 + 0.01 * ask.mean()

    @staticmethod
    def resolve(actions, source, dense=False):
        # 0/1 are terminal messages. 2 requests another source. Slot 8 is the boundary.
        # A request to the zero boundary is already resolved, without a slot hop.
        actions = actions.masked_fill((source == 8) & (actions == 2), 0)
        bank = F.pad(actions, (0, 1))
        values = actions.clone()
        active = actions == 2
        width = active.sum(1)
        depth = torch.zeros_like(width)
        reads = torch.zeros_like(width)
        if dense:
            cursor = torch.arange(8, device=actions.device).expand_as(actions)
            for _ in range(7):
                cursor = source[cursor.clamp_max(7)]
                values = torch.where(values == 2, bank.gather(1, cursor), values)
            depth.fill_(7)
            reads.fill_(56)
        else:
            row, slot = active.nonzero(as_tuple=True)
            cursor = slot
            for _ in range(7):
                if not len(row):
                    break
                cursor = source[cursor]
                message = bank[row, cursor]
                values[row, slot] = message
                reads.scatter_add_(0, row, torch.ones_like(row))
                depth[row.unique()] += 1
                pending = (message == 2).nonzero().flatten()
                row, slot, cursor = row[pending], slot[pending], cursor[pending]
        if (values == 2).any():
            raise RuntimeError("unresolved dependency at computation limit")
        return values, torch.stack((width, depth, reads), 1)

    def forward(self, x, dense=False):
        h, logits = self.encode(x)
        source = self.links.argmax(1)
        carry, work = self.resolve(logits.argmax(-1), source, dense)
        incoming = F.pad(carry, (0, 1))[:, source]
        answer = self.read(h, incoming).argmax(-1)
        return torch.cat((answer, carry[:, -1:]), 1), work
