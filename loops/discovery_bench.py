"""Paired operator discovery and transfer on unseen graph shapes."""
import argparse
import json
from pathlib import Path

import torch

from loops.discovery import Discovery, sample
from loops.induction_bench import views
from loops.operator_bench import score
from loops.reasoning import SEEDS
from loops.workspace import Workspace, episode


def train(m,seed,dense,steps=1200):
    device = next(m.parameters()).device
    opt = torch.optim.AdamW(m.parameters(),lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for i in range(steps):
        width = 4+(i//4)%3
        graph = ("single","chain","fork","join")[i%4]
        shots = (8,16,24)[(i//12)%3]
        x,y,q,t = sample(64,width,shots,seed*10000+i,graph,device=device)
        w = m.induce(x,y,dense=dense)
        pred = m.execute(w,q,width-1)[-1]
        loss = (pred-t).square().mean()+.0001*w.abs().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")


def slot_metrics(w,edges):
    n,_,d = w.shape
    used = w.reshape(n,2,d,2,d).ne(0).any(3).any(1)
    count = used.sum((1,2))
    truth = edges.sum((1,2))
    return dict(slots=float(count.float().mean()), truth=float(truth.float().mean()),
                slot_exact=float((count==truth).float().mean()),
                edge_exact=float((used==edges).flatten(1).all(1).float().mean()))


@torch.no_grad()
def evaluate(m,data,rounds,dense=False):
    x,y,q,t,*trace = data
    w = m.induce(x,y,dense=dense)
    metrics = slot_metrics(w,trace[0]) if trace else {}
    def final(program):
        return score(m.execute(program,q,rounds)[-1],t)
    return dict(rounds=[score(p,t) for p in m.execute(w,q,rounds)],
                swapped=final(w.roll(1,0)),unpruned=final(m.induce(x,y,dense=dense,prune=False)),
                ridge=final(m.induce(x,y,dense=True,prune=False)),
                **metrics)


def run(weights,inputs,output):
    output.mkdir(parents=True)
    data = torch.load(inputs,map_location="cuda",weights_only=True)
    for seed in SEEDS:
        for dense in (False,True):
            torch.manual_seed(seed)
            m = Discovery().cuda()
            train(m,seed,dense)
            m.eval().requires_grad_(False)
            tag = f"{seed}-{'dense' if dense else 'learned'}"
            torch.save(m.state_dict(),output/f"{tag}.pt")
            results = {}
            common = episode(512,8,71008,"chain",True,"cuda")
            results["common"] = evaluate(m,common,3,dense)
            old = Workspace().cuda().eval().requires_grad_(False)
            old.load_state_dict(torch.load(weights/f"{seed}-dynamic.pt",weights_only=True))
            x,y,q,t = common
            results["baseline"] = score(old.execute(old.induce(x,y)[0],q)[-1],t)
            for width in (4,6,8,12):
                for graph in ("single","chain","fork","diamond","parallel","fanin"):
                    for shots in (8,24):
                        batch = sample(512,width,shots,901+width,graph,device="cuda",trace=True)
                        key = f"{graph}-{width}-{shots}"
                        results[key] = evaluate(m,batch,width-1,dense)
            for family in ("base","sine","cubic"):
                batch = sample(512,6,24,975,"diamond",family,"cuda",trace=True)
                results[family] = evaluate(m,batch,5,dense)
            if not dense:
                evidence,target,quality = views(data,seed)
                results["adapters"] = quality
                transfer = {}
                for name,(x,y,_) in evidence.items():
                    w = m.induce(x,y)
                    for dst,(_,_,q) in evidence.items():
                        key = f"{name}-{dst}"
                        transfer[key] = score(m.execute(w,q,3)[-1],target)
                        transfer[key+"-swap"] = score(m.execute(w.roll(1,0),q,3)[-1],target)
                results["transfer"] = transfer
            (output/f"{tag}.json").write_text(json.dumps(results,allow_nan=False))
            print(tag,results["common"]["rounds"][-1],results["diamond-8-24"]["rounds"][-1],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","inputs","output"):
        parser.add_argument(name,type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
