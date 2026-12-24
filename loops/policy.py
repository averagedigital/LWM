"""Query-directed supervised policy with a fixed maximum number of slots."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from loops.models import build
from v3.data import batch, irregular


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = build("dynamic").requires_grad_(False)
        self.actions = nn.Sequential(nn.Linear(11, 32), nn.Tanh(), nn.Linear(32, 4))

    def fit(self):
        # Supervise two read decisions, execution eligibility and completion.
        op, a, b, seen, done = torch.cartesian_prod(torch.arange(7), *[torch.arange(2)]*4).T
        left, right = op >= 2, op >= 4
        ready = (~left | a.bool()) & (~right | b.bool()) & ~done.bool()
        finish = ready & (left | seen.bool())
        y = torch.stack((left, right, ready, finish), 1)
        features = torch.cat((F.one_hot(op, 7), torch.stack((a, b, seen, done), 1)), 1).float()
        opt = torch.optim.AdamW(self.actions.parameters(), lr=.05)
        for _ in range(250):
            loss = F.binary_cross_entropy_with_logits(self.actions(features), y.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not torch.equal(self.actions(features) > 0, y):
            raise RuntimeError("local action supervision failed")

    @torch.inference_mode()
    def execute(self, x, q, limit=None):
        b, n = x.shape[:2]
        rows = torch.arange(b, device=x.device)
        ops = x[..., 96:]
        base = self.core.op(ops)
        out = self.core.read(base)
        refs = torch.stack(self.core.routes(x, out.softmax(-1)).argmax(-1).chunk(2, 1), -1)
        flags = x.new_zeros(b, n, 4)
        reads = self.actions(torch.cat((ops, flags), -1))[..., :2] > 0
        # Constants read themselves. Unary operations repeat their only operand.
        first = torch.where(reads[..., 0], refs[..., 0], torch.arange(n, device=x.device))
        refs = torch.stack((first, torch.where(reads[..., 1], refs[..., 1], first)), -1)
        selected = torch.zeros_like(ops[..., 0], dtype=torch.bool)
        selected[rows, q] = True
        frontier = selected.clone()
        # Expand only newly requested dependencies. Duplicate destinations are idempotent.
        for _ in range(n):
            i, j, side = (frontier[..., None] & reads).nonzero(as_tuple=True)
            if not i.numel():
                break
            frontier.zero_()
            frontier[i, refs[i, j, side]] = True
            frontier &= ~selected
            selected |= frontier
            if not frontier.any():
                break
        seen = torch.zeros_like(selected)
        done = torch.zeros_like(selected)
        rounds = torch.zeros_like(q)
        peak = torch.zeros_like(q)
        updates = torch.zeros_like(q)
        for _ in range(n+1 if limit is None else limit):
            live = ~done[rows, q]
            flags[..., :2] = done[rows[:, None, None], refs]
            flags[..., 2] = seen
            flags[..., 3] = done
            act = self.actions(torch.cat((ops, flags), -1)) > 0
            active = selected & live[:, None] & act[..., 2]
            i, j = active.nonzero(as_tuple=True)
            if not i.numel():
                break
            msg = out[i[:, None], refs[i, j]].softmax(-1).flatten(1)
            out[i, j] = self.core.read(self.core.update(self.core.message(msg), base[i, j]))
            seen |= active
            done |= active & act[..., 3]
            width = active.sum(1)
            peak = torch.maximum(peak, width)
            updates += width
            rounds += live.long()
            if done[rows, q].all():
                return out[rows, q], dict(selected=selected.sum(1), rounds=rounds, peak=peak, updates=updates)
        raise RuntimeError("query unresolved within budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.22)
    model = Policy()
    model.core.load_state_dict(torch.load(args.folder / "dynamic.pt", map_location="cpu", weights_only=True))
    model.fit()
    torch.save(model.actions.state_dict(), args.folder / "actions.pt")
    model.cuda().eval()
    for d in (8, 64, 0):
        if d:
            x, q, y = batch(320, d, 31000000+d, answer_only=True)
        else:
            x, truth, q, _ = irregular(256, 128, 51000000)
            y = truth.gather(1, q[:, None]).flatten()
        x, q = x.cuda(), q.cuda()
        z, stats = model.execute(x, q)
        print(d, int((z.argmax(-1).cpu() == y).sum()), len(y),
              {k: (int(v.min()), float(v.float().mean()), int(v.max())) for k, v in stats.items()})
        samples = []
        for _ in range(4):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model.execute(x[:1], q[:1])
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-start)*1000)
        print("single graph ms", sorted(samples[1:])[1])
