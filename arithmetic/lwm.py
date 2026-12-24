import torch
from torch import nn



def digits(x, n):
    return x[..., None] // (10 ** torch.arange(n, device=x.device)) % 10


def examples(n, seed, test=False):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randint(10**8, (3*n, 2), generator=rng)
    a, b = x.sort(dim=1).values.T
    held = ((a * 100000000 + b) % 101 < 50)
    out = x[held == test][:n]
    if len(out) != n:
        raise ValueError("Insufficient examples in split")
    return out


class Workspace(nn.Module):
    def __init__(self, slots, interact=True, paired=False):
        super().__init__()
        self.slots = slots
        self.interact = interact
        self.paired = paired
        if paired:
            self.input = nn.Sequential(nn.Linear(20, 128), nn.GELU(), nn.Linear(128, 16))
            self.register_buffer("order", (torch.arange(slots)[:, None] + torch.arange(8)) % 8)
        else:
            self.input = nn.Linear(160, 128)
        self.position = nn.Parameter(torch.randn(9, 128)*0.1)
        self.step = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256),
                                  nn.GELU(), nn.Linear(256, 128))
        self.prev = nn.Embedding(11, 128)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 64),
                                  nn.GELU(), nn.Linear(64, 10))
        self.register_buffer("indices", torch.arange(9).clamp(max=slots-1))
        self.register_buffer("classes", torch.arange(10))

    def encode(self, x):
        d = digits(x, 8)
        features = (d[..., None] == self.classes).float()
        if self.paired:
            pairs = self.input(features.transpose(1, 2).flatten(2))
            h = pairs[:, self.order].flatten(2)
        else:
            h = self.input(features.flatten(1))[:, None]
        z = h + self.position[:self.slots]
        for _ in range(16 // self.slots):
            src = z
            if self.slots > 1 and self.interact:
                src = z + 0.25 * z.roll(1, 1)
            z = z + self.step(src)
        return z

    def parallel(self, z, previous=None):
        h = z.index_select(1, self.indices) + self.position
        return self.head(h + (self.prev.weight[10] if previous is None else self.prev(previous)))

    def serial(self, z, critic=None):
        h = z.index_select(1, self.indices) + self.position
        prev = self.prev.weight[10]
        outputs = []
        for state in h.unbind(1):
            logits = self.head(state + prev)
            if critic is not None:
                t = len(outputs)
                choices = logits.topk(2).indices
                votes = score(critic[:, t:t+1], choices.unsqueeze(-1))
                logits = torch.full_like(logits, -torch.inf).scatter(
                    1, choices, votes + logits.gather(1, choices))
            outputs.append(logits)
            prev = self.prev(logits.argmax(-1))
        return torch.stack(outputs, 1)


def score(logits, candidates):
    n = candidates.size(-1)
    return logits[:, :n].log_softmax(-1).gather(2, candidates.transpose(1, 2)).sum(1)
