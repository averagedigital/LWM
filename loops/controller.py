"""A supervised scheduler over an answer-trained Dynamic workspace."""
import torch
from torch import nn
from torch.nn import functional as F


def teach(net):
    # All opcode / operand availability combinations, independent of graph values.
    op, a, b = torch.cartesian_prod(torch.arange(7), torch.arange(2), torch.arange(2)).T
    ready = ((op < 2) | ((a == 1) & ((op < 4) | (b == 1)))).float()
    features = torch.cat((F.one_hot(op, 7), a[:, None], b[:, None]), 1).float()
    opt = torch.optim.AdamW(net.gate.parameters(), lr=.05)
    for _ in range(250):
        loss = F.binary_cross_entropy_with_logits(net.gate(features).flatten(), ready)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if not torch.equal(net.gate(features).flatten() > 0, ready.bool()):
        raise RuntimeError("scheduler failed readiness training")


class Controller(nn.Module):
    def __init__(self, executor):
        super().__init__()
        self.executor = executor
        self.gate = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 1))

    @torch.inference_mode()
    def execute(self, x, limit, verify=False):
        model = self.executor
        ops = x[..., 96:]
        base = model.op(ops)
        out = model.read(base)
        refs = torch.stack(model.routes(x, out.softmax(-1)).argmax(-1).chunk(2, 1), -1)
        row = torch.arange(len(x), device=x.device)[:, None, None]
        done = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        masks = []
        for _ in range(limit):
            features = torch.cat((ops, done[row, refs].float()), -1)
            active = (self.gate(features).squeeze(-1) > 0) & ~done
            i, j = active.nonzero(as_tuple=True)
            if i.numel() == 0:
                break
            masks.append(active)
            msg = out[i[:, None], refs[i, j]].softmax(-1).flatten(1)
            out[i, j] = model.read(model.update(model.message(msg), base[i, j]))
            if not verify or len(masks) > 1:
                done |= active
        return out.masked_fill(~done[..., None], float("-inf")), masks, refs
