"""Frozen primitives, composition laws and delayed execution of ordered segments."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.operator_workspace import Workspace, programs, execute
from loops.operator_bench import score
from loops.reasoning import SEEDS


def freeze(model):
    model.ops.requires_grad_(False)
    model.decode.requires_grad_(False)
    return model


def association(model, ids):
    a,b,c = (model.prepare(part) for part in torch.tensor_split(ids, 3, dim=1))
    return F.mse_loss(model.compose(model.compose(a,b), c), model.compose(a, model.compose(b,c)))


def shear(ids, x):
    # Three directed edges, each with a positive and a negative update.
    for op in ids.unbind(1):
        src = op % 3
        v = x.gather(2, src[:,None,None].expand(-1,x.size(1),1)).tanh()
        x = x + v * ((1-2*(op//3))[:,None]*F.one_hot(src+1, 4))[:,None]
    return x


class Hybrid(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        width = 32 if nonlinear else 16
        self.ops = nn.Embedding(6, width)
        with torch.no_grad():
            self.ops.weight.zero_()
            self.ops.weight[:, :16] = torch.eye(4).flatten()
        self.correction = nn.Sequential(nn.Linear(2*width, 96), nn.GELU(), nn.Linear(96, width))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def compose(self, a, b):
        left, right = a[..., :16].unflatten(-1,(4,4)), b[..., :16].unflatten(-1,(4,4))
        result = (left @ right).flatten(-2)
        if a.size(-1) == 32:
            # Approximate tanh of the intermediate argument by tanh of the input.
            extra = (a[...,16:].unflatten(-1,(4,4)) @ right).flatten(-2) + b[...,16:]
            result = torch.cat((result, extra), -1)
        return result + self.correction(torch.cat((a,b), -1))

    def answer(self, slot, x):
        y = x @ slot[..., :16].unflatten(-1,(4,4))
        if slot.size(-1) == 32:
            y = y + x.tanh() @ slot[...,16:].unflatten(-1,(4,4))
        return y


def compile_slots(m, ids, count, tree):
    n, depth = ids.shape
    if count < 1 or depth % count or tree not in ("balanced","left","right"):
        raise ValueError("invalid segmentation or tree")
    h = m.ops(ids).reshape(n*count, depth//count, -1)
    if tree == "balanced":
        while h.size(1) > 1:
            pairs = m.compose(h[:, :-1:2], h[:, 1::2])
            h = torch.cat((pairs, h[:, -1:]), 1) if h.size(1)%2 else pairs
        value = h[:, 0]
    else:
        sequence = h.unbind(1)
        if tree == "right":
            sequence = sequence[::-1]
        value = sequence[0]
        for op in sequence[1:]:
            value = m.compose(value, op) if tree == "left" else m.compose(op, value)
    return value.reshape(n, count, -1)


def apply_slots(m, slots, x):
    for p in slots.unbind(1):
        x = m.answer(p, x)
    return x


@torch.no_grad()
def pack_bounded(ops):
    """Greedy shear control for inputs in [-1,1]. Bound each substitution locally."""
    n, depth, _ = ops.shape
    rows = torch.arange(n, device=ops.device)
    index = torch.zeros_like(rows)
    storage = torch.empty_like(ops)
    current = ops[:, 0]
    radius = ops.new_ones(n,1,4)
    eye = torch.eye(4, device=ops.device, dtype=ops.dtype)
    for op in ops[:, 1:].unbind(1):
        a,b = current.reshape(n,2,4,4).unbind(1)
        c,d = op.reshape(n,2,4,4).unbind(1)
        # |tanh(xA+tanh(x)B)-tanh(x)| <= |x| |A-I| + 1 |B|
        shift = radius @ (a-eye).abs() + b.abs().sum(1,keepdim=True)
        cut = (shift @ d.abs()).amax((1,2)) > 1e-4
        storage[rows[cut],index[cut]] = current[cut]
        index += cut.long()
        next_radius = radius @ a.abs() + b.abs().sum(1,keepdim=True)
        radius = torch.where(cut[:,None,None], next_radius, radius)
        merged = torch.stack((a @ c, b @ c + d),1).flatten(1)
        current = torch.where(cut[:,None], op, merged)
    storage[rows,index] = current
    return [(rows[index == i], storage[index == i, :i+1].contiguous())
            for i in index.unique().tolist()]


def uniform_slots(m, ids, count):
    return torch.cat([compile_slots(m, part, 1, "left")
                      for part in torch.tensor_split(ids, count, dim=1)], 1)


@torch.no_grad()
def bounded_scores(m, data):
    ids,x,y = data
    bank = pack_bounded(m.ops(ids))
    pred = torch.empty_like(y)
    uniform = torch.empty_like(y)
    counts = torch.empty_like(ids[:,0])
    for rows,slots in bank:
        pred[rows] = apply_slots(m, slots, x[rows])
        counts[rows] = slots.size(1)
        uniform[rows] = apply_slots(m, uniform_slots(m, ids[rows], slots.size(1)), x[rows])
    return dict(**score(pred,y), uniform=score(uniform,y), mean_slots=float(counts.float().mean()),
                max_slots=int(counts.max()), histogram=counts.bincount().tolist())


def sample(depth, seed, nonlinear, held=False, n=128, args=8):
    ids = programs(n, depth, seed, held)
    x = 2*torch.rand(n, args, 4, generator=torch.Generator().manual_seed(seed+10000000))-1
    y = (shear if nonlinear else execute)(ids, x)
    return ids.cuda(), x.cuda(), y.cuda()


@torch.no_grad()
def fit_primitives(m, batches):
    ids, x, y = (torch.cat(column).cpu() for column in zip(*batches))
    if ids.size(1) != 1:
        raise ValueError("calibration requires single actions")
    features = torch.cat((x, x.tanh()), -1) if m.ops.embedding_dim == 32 else x
    for i, weight in enumerate(m.ops.weight):
        take = ids[:, 0] == i
        a, b = features[take].flatten(0,1).double(), y[take].flatten(0,1).double()
        fit = torch.linalg.lstsq(a, b)
        if fit.rank != a.size(1):
            raise ValueError("insufficient primitive coverage")
        weight.copy_(fit.solution.flatten())


def fit(m, batches, assoc=False):
    opt = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),
                            lr=.001, weight_decay=0.)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(batches))
    for ids,x,y in batches:
        pred = apply_slots(m, compile_slots(m, ids, 1, "balanced"), x)
        loss = F.mse_loss(pred, y)
        if assoc and ids.size(1) >= 3:
            loss = loss + association(m, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.)
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite fit")


@torch.no_grad()
def measure(m, tests):
    results = {}
    for d, (ids,x,y) in tests.items():
        scores = {}
        for count in sorted({1,2,4,8,d}):
            slots = compile_slots(m, ids, count, "balanced")
            scores[count] = score(apply_slots(m, slots, x), y)
        results[d] = scores
    return results


def run(weights, output):
    output.mkdir(parents=True)
    for nonlinear in (False, True):
        tests = {d:sample(d, 80100+d, nonlinear, True, 512, 32) for d in (8,16,32,64)}
        for seed in SEEDS:
            base = seed*10000+2000
            train = [sample(i%7+2, base+i, nonlinear) for i in range(1600)]
            primitive = Hybrid(nonlinear).cuda()
            fit_primitives(primitive, [sample(1, base+2000+i, nonlinear) for i in range(1200)])
            if nonlinear:
                bounded = {d: bounded_scores(primitive, v) for d,v in tests.items()}
                (output/f"{seed}-bounded.json").write_text(json.dumps(bounded, allow_nan=False))
            cases = ["product", "hybrid"]
            if not nonlinear:
                cases += ["joint","frozen","assoc"]
            for name in cases:
                torch.manual_seed(seed)
                if name in ("product","hybrid"):
                    m = Hybrid(nonlinear).cuda()
                    m.ops.load_state_dict(primitive.ops.state_dict())
                    m.ops.requires_grad_(False)
                else:
                    m = Workspace("operator").cuda()
                    m.load_state_dict(torch.load(weights/f"{seed}-operator.pt", weights_only=True))
                    if name != "joint":
                        freeze(m)
                if name != "product":
                    fit(m, train, name == "assoc")
                result = measure(m.eval(), tests)
                tag = f"{seed}-{'shear' if nonlinear else 'linear'}-{name}"
                print(tag, [round(v[1]["accuracy"],4) for v in result.values()],
                      result[16][16]["accuracy"], flush=True)
                (output/f"{tag}.json").write_text(json.dumps(result, allow_nan=False))
                torch.save(m.state_dict(), output/f"{tag}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
