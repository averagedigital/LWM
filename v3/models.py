import torch
from torch import nn
from torch.nn import functional as F


class Workspace(nn.Module):
    """Two attention reads per slot. The third output class requests another update."""
    def __init__(self, adaptive=True, anchored=False):
        super().__init__()
        self.adaptive = adaptive
        self.anchored = anchored
        self.compact = False
        self.address = nn.Linear(32, 128, bias=False)
        self.sharpness = nn.Parameter(torch.tensor(32.))
        self.op = nn.Linear(7, 416)
        self.message = nn.Linear(6, 416)
        self.update = nn.GRUCell(416, 416)
        self.read = nn.Linear(416, 3)

    def forward(self, x, depth):
        history = []
        for logits, steps in self.iterate(x, depth):
            history.append(logits)
        return torch.stack(history), steps

    def iterate(self, x, depth):
        b, n, _ = x.shape
        ids = F.normalize(self.address(x[..., :96].reshape(b, n, 3, 32)), dim=-1)
        key, left, right = ids.unbind(2)
        q = torch.cat((left, right), 1)
        edges = ((q @ key.transpose(1, 2)) * self.sharpness).softmax(-1)
        state = self.op(x[..., 96:])
        initial = state
        out = self.read(state)
        steps = torch.zeros_like(out[..., 0])
        yield out, steps
        for _ in range(depth):
            active = out.argmax(-1) == 2 if self.adaptive else torch.ones_like(steps, dtype=torch.bool)
            if not self.training and self.adaptive and not active.any():
                break
            steps = steps + active
            msg = torch.cat((edges @ out.softmax(-1)).chunk(2, 1), -1)
            base = initial if self.anchored else state
            if self.compact:
                rows, slots = active.nonzero(as_tuple=True)
                state = state.clone()
                state[rows, slots] = self.update(self.message(msg[rows, slots]), base[rows, slots])
            else:
                updated = self.update(self.message(msg).flatten(0, 1), base.flatten(0, 1)).view_as(state)
                state = torch.where(active[..., None], updated, state) if self.adaptive else updated
            out = self.read(state)
            yield out, steps


class Baseline(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.core = nn.GRU(103, 368, bidirectional=True, batch_first=True)
            self.read = nn.Linear(736, 3)
        else:
            d = 176 if kind == "transformer" else 352
            self.embed = nn.Linear(7 if kind == "addressed" else 103, d)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(d, 4, d*2, dropout=0., batch_first=True)
                for _ in range(4 if kind == "transformer" else 1))
            self.read = nn.Linear(d, 3)

    def forward(self, x, depth):
        if self.kind == "gru":
            return self.read(self.core(x)[0])[None], None
        mask = None
        if self.kind == "addressed":
            # Give two heads each reference, using an exact nearest-key lookup.
            key, left, right = x[..., :96].chunk(3, -1)
            match = torch.stack((left, right), 1) @ key[:, None].transpose(-1, -2)
            mask = (match < match.amax(-1, keepdim=True)).repeat(1, 2, 1, 1).flatten(0, 1)
            x = x[..., 96:]
        h = self.embed(x)
        if self.kind == "transformer":
            for layer in self.layers:
                h = layer(h)
            return self.read(h)[None], None
        trace = [self.read(h)]
        for _ in range(depth):
            h = self.layers[0](h, src_mask=mask)
            trace.append(self.read(h))
        return torch.stack(trace), None
