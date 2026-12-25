"""Compositional generalization with novel rules or a bank of known operations."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from loops.library import Library, operators, tasks, remember, recall
from loops.operator_bench import score
from loops.reasoning import SEEDS

KINDS = ("expand","shared","compact","transformer","perceiver","mlp")


def budget(kind):
    # Forward matrix FLOPs per 24 demonstrations and 32 queries, including LU.
    def regression(k,b,q):
        solve = 16*(8*b*(k*k+k)+k**3/3+k*k)
        route = 3*32*64
        return solve+route+3*q*8*b*4
    def attention(n,k):
        return 2*(n+k)*64**2+2*n*k*64
    if kind=="expand":
        macs = regression(18,12,6)+regression(24,13,32)+168
    elif kind in ("shared","compact"):
        macs = regression(24,12 if kind=="shared" else 2,32)
    elif kind=="mlp":
        macs = 24*(8+168)*168+32*(172+4)*168
    else:
        n = 16 if kind=="perceiver" else 24
        macs = 24*8*64+32*4*64+attention(n,n)+n*2*64*160
        macs += attention(32,n)+32*64*68
        if kind=="perceiver":
            macs += attention(n,24)
    return int(2*macs)


class Predictor(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=="mlp":
            self.encode = nn.Sequential(nn.Linear(8,168),nn.GELU(),nn.Linear(168,168))
            self.out = nn.Sequential(nn.Linear(172,168),nn.GELU(),nn.Linear(168,4))
        else:
            self.encode = nn.Linear(8,64)
            self.block = nn.TransformerEncoderLayer(64,4,160,dropout=0.,batch_first=True)
            if kind=="perceiver":
                self.seed = nn.Parameter(torch.randn(16,64)*.1)
                self.read = nn.MultiheadAttention(64,4,batch_first=True)
            self.query = nn.Linear(4,64)
            self.decode = nn.MultiheadAttention(64,4,batch_first=True)
            self.out = nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,4))

    def create(self,x,y):
        h = self.encode(torch.cat((x,y-x),2))
        if self.kind=="mlp":
            return h.mean(1,keepdim=True)
        if self.kind=="perceiver":
            h = self.read(self.seed.expand(len(h),-1,-1),h,h,need_weights=False)[0]
        return self.block(h)

    def apply_program(self,z,q):
        if self.kind=="mlp":
            h = torch.cat((z.expand(-1,q.size(1),-1),q),2)
        else:
            v = self.query(q)
            h = v+self.decode(v,z,z,need_weights=False)[0]
        return (q+self.out(h)).unsqueeze(0)


def train(m,seed,steps=1200):
    device = next(m.parameters()).device
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for i in range(steps):
        key = seed*10000+2*i
        x,y,q,t = tasks(operators(64,key,device),64,24,key+1,"seen")
        z = m.create(x,y)
        loss = (m.apply_program(z,q)[-1]-t).square().mean()
        if m.kind=="expand":
            loss = loss+.0001*z[1][:,2].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")


@torch.no_grad()
def evaluate(m):
    results = {}
    rules = operators(16,8101,"cuda")
    for graph in ("seen","held","fork"):
        x,y,q,t = tasks(rules,512,24,8112,graph)
        z = m.create(x,y)
        results[graph] = [score(v,t) for v in m.apply_program(z,q)]
        if m.kind=="expand":
            w,extra = z
            results[graph+"_rate"] = float(extra[:,2].mean())
            results[graph+"_off"] = score(m.execute(m.induce(x,y),q,3)[-1],t)
            results[graph+"_swap"] = score(m.apply_program((w.roll(1,0),extra.roll(1,0)),q)[-1],t)
    return results


@torch.no_grad()
def reuse(m,path):
    rules = operators(16,9120,"cuda")
    bank = remember(m,rules,9121)
    torch.save(bank,path)
    bank = torch.load(path,weights_only=True)
    foreign = remember(m,operators(16,9122,"cuda"),9123)
    results = {}
    for graph in ("held","fork"):
        x,y,q,t = tasks(rules,512,8,9131,graph)
        w = recall(m,bank,x,y)
        programs = dict(recall=w,swapped=w.roll(1,0),foreign=recall(m,foreign,x,y),
                        fresh=m.induce(x,y))
        results[graph] = {k:score(m.execute(v,q,3)[-1],t) for k,v in programs.items()}
    return results


@torch.no_grad()
def with_memory(m,bank,x,y,q):
    w = recall(m,bank,x,y)
    hit = (m.execute(w,x,3)[-1]-y).abs().amax((1,2))<=.1
    out = torch.empty_like(q)
    if hit.any():
        out[hit] = m.execute(w[hit],q[hit],3)[-1]
    if (~hit).any():
        z = m.create(x[~hit],y[~hit])
        out[~hit] = m.apply_program(z,q[~hit])[-1]
    return out,hit


@torch.no_grad()
def integrated(output):
    for seed in SEEDS:
        m = Library("expand").cuda().eval().requires_grad_(False)
        m.load_state_dict(torch.load(output/f"{seed}-expand.pt",weights_only=True))
        known = operators(4,9421,"cuda")
        path = output/f"{seed}-expand-bank.pt"
        torch.save(remember(m,known,9422),path)
        bank = torch.load(path,weights_only=True)
        results = {}
        for case,rules in (("known",known),("novel",operators(16,8101,"cuda"))):
            x,y,q,t = tasks(rules,512,24,8112,"held")
            out,hit = with_memory(m,bank,x,y,q)
            fresh = m.apply_program(m.create(x,y),q)[-1]
            # Lookup, demonstration verification, then either recall or induction.
            cost = 2*(24*8*13*(12+4)+3*24*8*12*4)
            rate = float(hit.float().mean())
            total = cost+rate*2*3*32*8*12*4+(1-rate)*budget("expand")
            results[case] = dict(hit=rate,full=score(out,t),fresh=score(fresh,t),flops=total)
        (output/f"{seed}-integrated.json").write_text(json.dumps(results,allow_nan=False))


def run(output):
    output.mkdir(parents=True)
    for seed in SEEDS:
        for kind in KINDS:
            torch.manual_seed(seed)
            m = (Library(kind) if kind in KINDS[:3] else Predictor(kind)).cuda()
            start = perf_counter()
            train(m,seed)
            m.eval().requires_grad_(False)
            tag = f"{seed}-{kind}"
            stats = dict(seconds=perf_counter()-start,flops=budget(kind),params=sum(p.numel() for p in m.parameters()))
            stats.update(evaluate(m))
            if kind=="shared":
                stats["memory"] = reuse(m,output/f"{tag}-bank.pt")
            (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
            torch.save(m.state_dict(),output/f"{tag}.pt")
            print(tag,stats["seconds"],stats["held"][-1],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--memory-only",action="store_true")
    args = parser.parse_args()
    if not args.memory_only:
        run(args.output)
    integrated(args.output)
