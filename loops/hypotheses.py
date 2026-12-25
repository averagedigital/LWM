"""Prune inferred edges and compare operator hypotheses on reserved demonstrations."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from loops.discovery import Discovery, sample
from loops.discovery_bench import slot_metrics
from loops.operator_bench import score
from loops.reasoning import SEEDS


class Pruner(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,1))

    def forward(self,w):
        n,_,d = w.shape
        blocks = w.reshape(n,2,d,2,d)
        power = blocks.square().sum(3)
        total = power.sum(1)
        features = torch.stack(((total+1e-8).log(), power[:,1]/(total+1e-8),
                                total/(total.sum(1,keepdim=True)+1e-8),
                                total/(total.sum(2,keepdim=True)+1e-8)),-1)
        logits = self.net(features).squeeze(-1)
        return (blocks*(logits>0)[:,None,:,None,:]).flatten(1,3),logits


def candidates(m,p,x,y):
    sparse = m.induce(x,y)
    return torch.stack((p(sparse)[0],sparse,m.induce(x,y,dense=True,prune=False)),1)


def choose(m,p,x,y):
    if x.size(1)<4:
        raise ValueError("need at least four demonstrations for selection")
    k = x.size(1)//4
    bank = candidates(m,p,x[:,:-k],y[:,:-k])
    pred = m.execute(bank.flatten(0,1),x[:,-k:].repeat_interleave(3,0),x.size(2)-1)[-1]
    err = (pred.view(len(x),3,k,-1)-y[:,None,-k:]).square().mean((2,3))
    ids = err.argmin(1)
    return candidates(m,p,x,y)[torch.arange(len(x),device=x.device),ids],ids


def train(m,seed,steps=600):
    device = next(m.parameters()).device
    torch.manual_seed(seed)
    p = Pruner().to(device)
    opt = torch.optim.AdamW(p.parameters(),lr=.01)
    for i in range(steps):
        graph = ("chain","join","single","fork")[i%4]
        x,y,_,_,edges = sample(64,4+i//4%3,(8,24)[i//12%2],seed*1000+i,graph,
                               device=device,trace=True)
        _,logits = p(m.induce(x,y))
        loss = nn.functional.binary_cross_entropy_with_logits(logits,edges.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return p.eval()


@torch.no_grad()
def evaluate(m,p,data):
    x,y,q,t,edges = data
    d = x.size(2)
    selected,ids = choose(m,p,x,y)
    learned,old,dense = candidates(m,p,x,y).unbind(1)
    raw = m.induce(x,y,prune=False).reshape(len(x),2*d,2,d)
    fixed = (raw*(raw.norm(dim=2,keepdim=True)>.05)).flatten(1,2)
    results = {"choices":ids.bincount(minlength=3).tolist()}
    errors = []
    for name,w in (("pruned",learned),("original",old),("dense",dense),
                   ("fixed",fixed),("selected",selected)):
        pred = m.execute(w,q,d-1)[-1]
        results[name] = {**score(pred,t),**slot_metrics(w,edges)}
        errors.append((pred-t).abs().amax(2).le(.1).float().mean(1))
    results["oracle"] = float(torch.stack(errors[:3]).amax(0).mean())
    return results


def run(weights,output):
    output.mkdir(parents=True)
    for seed in SEEDS:
        m = Discovery().cuda().eval().requires_grad_(False)
        m.load_state_dict(torch.load(weights/f"{seed}-learned.pt",weights_only=True))
        p = train(m,seed)
        results = {}
        for d in (6,12):
            for graph in ("chain","diamond","parallel","fanin"):
                for k in (8,24):
                    data = sample(512,d,k,8500+d,graph,device="cuda",trace=True)
                    results[f"{graph}-{d}-{k}"] = evaluate(m,p,data)
        torch.save(p.state_dict(),output/f"{seed}.pt")
        (output/f"{seed}.json").write_text(json.dumps(results,allow_nan=False))
        print(seed,results["chain-12-24"]["pruned"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    run(**vars(parser.parse_args()))
