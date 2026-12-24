"""One shared token-to-slot map for all layers of the frozen decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def prior(x, size=16):
    n = len(x)
    tokens = (torch.arange(n, device=x.device) + .5) * size / n
    centers = torch.arange(size, device=x.device) + .5
    return -2 * (tokens[None] - centers[:, None]).square()


class Slots(nn.Module):
    def __init__(self, hidden, width=128, size=16):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(size, width) * .1)
        self.encode = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.LayerNorm(width))
        self.query = nn.Linear(width, width)
        self.mix = nn.MultiheadAttention(width, 4, dropout=0.)
        self.step = nn.GRUCell(width, width)

    def forward(self, hidden, rounds):
        if not len(hidden) or rounds < 1:
            raise ValueError("nonempty prompt and positive round count required")
        keys = self.encode(hidden.float())
        bias = prior(hidden, len(self.seed))
        states = self.seed
        for _ in range(rounds):
            weights = (bias + self.query(states) @ keys.T / keys.size(-1)**.5).softmax(-1)
            reads = weights @ keys
            shared, _ = self.mix(reads, reads, reads, need_weights=False)
            states = self.step(reads + shared, states)
        return (bias + self.query(states) @ keys.T / keys.size(-1)**.5).softmax(-1)


def compress(cache, weights):
    start = cache.size(-2) - weights.size(1)
    if start < 0:
        raise ValueError("token map exceeds cache length")
    return torch.cat((cache[..., :start, :], weights.to(cache.dtype) @ cache[..., start:, :]), -2)


def anchor(weights, positions):
    """Dedicate distinct slots to numeric tokens near their original relative position."""
    size, length = weights.shape
    if len(positions) > size:
        raise ValueError("more numeric tokens than slots")
    result = weights.clone()
    previous = -1
    for i, pos in enumerate(positions):
        nearest = int((pos + .5) * size / length)
        slot = min(max(previous+1, nearest), size-len(positions)+i)
        result[slot].zero_()
        result[slot, pos] = 1
        previous = slot
    return result
