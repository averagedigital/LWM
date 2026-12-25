"""Paired training and evaluation of the operator workspace."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from loops.operator_bench import score
from loops.reasoning import SEEDS
from loops.workspace import KINDS, Workspace, acquire, episode, select


def train(model,batches):
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(batches))
    for x,y,q,t in batches:
        w,logits,_ = model.induce(x,y)
        pred = model.execute(w,q)
        hit = (pred.detach()-t).abs().amax(-1).le(.1).float().mean(2)
        fit = F.mse_loss(pred[-1],t)
        loss = fit + .01*F.binary_cross_entropy_with_logits(logits,hit.T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite workspace fit")


def uniform_counts(n, requests, device):
    base, remainder = divmod(4*n + 12*requests, n)
    return base + (torch.arange(n, device=device) < remainder).long()


@torch.no_grad()
def evaluate(m,data):
    x,y,q,t = data
    x8,y8 = x[:,:8],y[:,:8]
    w,logits,count = m.induce(x8,y8)
    pred = m.execute(w,q)
    depth = select(logits,.9)
    early = m.answer(w,q,depth)
    torch.testing.assert_close(early,pred[depth-1,torch.arange(len(x),device=x.device)],
                               atol=1e-4,rtol=1e-4)
    result = dict(rounds=[score(p,t) for p in pred],early=score(early,t),
                  depth=float(depth.float().mean()),slots=float(count.float().mean()),
                  histogram=count.bincount(minlength=9).tolist(),
                  swapped=score(m.execute(w.roll(1,0),q)[-1],t),
                  no_updates=score(m.execute(torch.cat((w[:,:8]+w[:,8:],torch.zeros_like(w[:,8:])),1),q)[-1],t))
    if m.kind == "dynamic":
        initial = m.induce(x[:,:4],y[:,:4])
        updated,_,_,need = acquire(m,x[:,:4],y[:,:4],initial,
                                   lambda rows:(x[rows,4:],y[rows,4:]),.9)
        small = m.execute(initial[0],q)[-1]
        full = m.execute(m.induce(x,y)[0],q)[-1]
        active = m.execute(updated,q)[-1]
        g = torch.Generator(device=x.device).manual_seed(761)
        random = need[torch.randperm(len(x),generator=g,device=x.device)]
        counts = uniform_counts(len(x), int(need.sum()), x.device)
        uniform = torch.empty_like(q)
        for k in counts.unique().tolist():
            rows = counts == k
            plan = m.induce(x[rows,:k], y[rows,:k])[0]
            uniform[rows] = m.execute(plan, q[rows])[-1]
        result.update(uniform=score(uniform,t),four=score(small,t),sixteen=score(full,t),active=score(active,t),
                      requested=float(need.float().mean()),
                      random=score(torch.where(random[:,None,None],full,small),t))
    return result


def ablation_batches(seed, exposed, device, steps=1200):
    family = "mixed" if exposed else "one_source"
    return [episode(96,(4,8,16)[i%3],seed*10000+i,family,False,device) for i in range(steps)]


def ablate(output):
    output.mkdir(parents=True)
    data = episode(1024,16,81006,"two_parent",True,"cuda")
    for seed in SEEDS:
        for exposed in (False,True):
            batches = ablation_batches(seed, exposed, "cuda")
            for single in (True,False):
                torch.manual_seed(seed)
                m = Workspace(single=single).cuda()
                train(m,batches)
                results = evaluate(m.eval(),data)
                tag = f"{seed}-{'single' if single else 'both'}-{'seen' if exposed else 'unseen'}"
                (output/f"{tag}.json").write_text(json.dumps(results,allow_nan=False))
                print(tag,results["rounds"][-1]["accuracy"],flush=True)


def run(output):
    output.mkdir(parents=True)
    tests = {k:episode(1024,16,81001+i,k,True,"cuda")
             for i,k in enumerate(("single","pair","chain","fork","reverse","two_parent","mixed"))}
    for seed in SEEDS:
        batches = ablation_batches(seed, True, "cuda")
        for kind in KINDS:
            torch.manual_seed(seed)
            m = Workspace(kind).cuda()
            start = perf_counter()
            train(m,batches)
            m.eval()
            stats = dict(seconds=perf_counter()-start,params=sum(p.numel() for p in m.parameters()),
                         tests={k:evaluate(m,v) for k,v in tests.items()})
            tag = f"{seed}-{kind}"
            (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
            torch.save(m.state_dict(),output/f"{tag}.pt")
            print(tag,stats["seconds"],[round(v["accuracy"],4) for v in stats["tests"]["chain"]["rounds"]],
                  stats["tests"]["mixed"]["slots"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    torch.set_num_threads(2)
    parser.add_argument("--ablate",action="store_true")
    args = parser.parse_args()
    (ablate if args.ablate else run)(args.output)
