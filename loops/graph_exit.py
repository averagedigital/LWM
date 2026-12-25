"""Fit stopping hazards on frozen states and time true batch compaction."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from loops.reasoning import Block, D, SEEDS, examples


def probabilities(logits):
    p = logits.sigmoid()
    remain = F.pad((1-p).cumprod(1), (1, 0), value=1.)
    return F.pad(p, (0, 1), value=1.)*remain


def features(h, prev, logits):
    return torch.cat((h, h-prev, logits), -1)


@torch.no_grad()
def compact(model, x, e, q, gate):
    ids = torch.arange(len(x), device=x.device)
    pred, steps = torch.empty_like(q), torch.empty_like(q)
    h = model.init(x)
    for t in range(1, 9):
        r = torch.arange(len(x), device=x.device)
        prev = h[r, q]
        h = model.update(x, e, h, [])
        state = h[r, q]
        z = model.head(state)
        done = gate(features(state, prev, z)) if t < 8 else torch.ones_like(q, dtype=torch.bool)
        pred[ids[done]] = z[done].argmax(1)
        steps[ids[done]] = t
        keep = ~done
        ids = ids[keep]
        if not len(ids):
            break
        x, e, q, h = x[keep], e[keep], q[keep], h[keep]
    return pred, steps


def mixed(n, seed):
    x,e,y,_,level = examples(n, 8, seed, device="cuda")
    depth = torch.arange(n, device=x.device)%8+1
    q = (level==depth[:,None]).long().argmax(1)
    return x,e,q,y[torch.arange(n,device=x.device),q]


@torch.no_grad()
def trace(model, data):
    x,e,q,y = data
    z,h = model(x,e,8,8)
    row = torch.arange(len(x),device=x.device)
    a = torch.stack([model.init(x),*h],1)[row,:,q]
    logits = z[:,row,q].transpose(0,1)
    return features(a[:,1:],a[:,:-1],logits), logits


def timed(call, n):
    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(24):
        torch.cuda.synchronize()
        start = perf_counter()
        call()
        torch.cuda.synchronize()
        if i >= 4:
            times.append(1000*(perf_counter()-start))
    return dict(ms=median(times), per_second=1000*n/median(times),
                peak_mb=torch.cuda.max_memory_allocated()/2**20)


def select_exit(results, target):
    feasible = [r for r in results if r[0] >= target]
    if not feasible:
        raise ValueError("no exit policy meets held accuracy floor")
    return min(feasible, key=lambda r: (r[1], -r[0]))


def run(weights, output):
    output.mkdir(parents=True)
    for seed in SEEDS:
        m = Block().cuda().eval().requires_grad_(False)
        m.load_state_dict(torch.load(weights/f"{seed}-plain-adaptive-2-8.pt",weights_only=True))
        train, held, test = [mixed(n,s) for n,s in [(8192,4021),(2048,4022),(4096,4023)]]
        a,z = trace(m,train)
        ce = F.cross_entropy(z.flatten(0,1),train[-1][:,None].expand(-1,8).reshape(-1),
                             reduction="none").view(-1,8)
        val, vz = trace(m,held)
        results = []
        cost = torch.arange(1,9,device="cuda")
        for price in (.0,.01,.05):
            torch.manual_seed(seed)
            gate = nn.Sequential(nn.Linear(2*D+2,32),nn.GELU(),nn.Linear(32,1)).cuda()
            opt = torch.optim.AdamW(gate.parameters(),lr=.004)
            for _ in range(600):
                idx = torch.randint(len(a),(256,),device="cuda")
                p = probabilities(gate(a[idx,:-1]).squeeze(-1))
                loss = (p*(ce[idx]+price*cost)).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            gate.eval().requires_grad_(False)
            raw = gate(val).squeeze(-1)
            for threshold in (-2.,0.,2.):
                exit_at = (raw>threshold).masked_fill(cost==8,True).long().argmax(1)
                pred = vz[torch.arange(len(val),device="cuda"),exit_at].argmax(1)
                results.append((float((pred==held[-1]).float().mean()),float(exit_at.float().mean()+1),
                                price,threshold,gate))
        target = float((vz[:,-1].argmax(1)==held[-1]).float().mean())-.01
        acc,mean,price,threshold,gate = select_exit(results, target)
        call = lambda: compact(m,*test[:3],lambda v: gate(v).squeeze(-1)>threshold)
        pred, steps = call()
        _, full = trace(m,test)
        row = torch.arange(len(pred),device="cuda")
        def fixed():
            state = m.init(test[0])
            for _ in range(8):
                state = m.update(test[0],test[1],state,[])
            return m.head(state[row,test[2]]).argmax(1)
        if not torch.equal(fixed(),full[:,-1].argmax(1)):
            raise ValueError("fixed exit does not match replay")
        stats = dict(validation_met=acc >= target,price=price,threshold=threshold,
                     accuracy=float((pred==test[-1]).float().mean()),steps=float(steps.float().mean()),
                     step_counts=steps.bincount(minlength=9).tolist(),
                     fixed=(full.argmax(-1)==test[-1][:,None]).float().mean(0).tolist(),
                     mismatches=int((pred!=full[row,steps-1].argmax(1)).sum()),
                     compact=timed(call,len(test[0])),dense=timed(fixed,len(test[0])))
        torch.save(gate.state_dict(),output/f"{seed}.pt")
        (output/f"{seed}.json").write_text(json.dumps(stats))
        print(stats,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
