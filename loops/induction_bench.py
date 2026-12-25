"""Frozen operator induction, decision probes and transfer across digit modalities."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.graph_observe import adapter, symbols
from loops.induction import Generator, episode, transform
from loops.operator_bench import score, intervention
from loops.reasoning import SEEDS


def digit_tasks(n, shots, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    rule = episode(n,shots,seed,True,device)[-1]
    rule[:,2] = rule[:,2].sign()
    rule[:,3] = 0
    grid = torch.cartesian_prod(*[torch.arange(-3,4,device=device)]*4).float()/3
    inputs = grid.expand(n,-1,-1)
    outputs = transform(rule,inputs)
    valid = outputs.abs().amax(-1) <= 1
    if valid.sum(1).min() < shots+32:
        raise ValueError("insufficient distinct digit arguments")
    order = torch.rand(valid.shape,device=device,generator=g).masked_fill(~valid,2).argsort(1)
    rows = torch.arange(n,device=device)[:,None]
    x = grid[order[:,:shots+32]]
    y = outputs[rows,order[:,:shots+32]]
    return x[:,:shots], y[:,:shots], x[:,shots:], y[:,shots:], rule


def gates(z):
    return z[...,0].flatten(1).softmax(1).view(-1,4,4)


def features(m,x,y,z):
    err = (m.apply_slot(z,x)-y).abs()
    return torch.stack((err.mean((1,2)),err.amax((1,2)),gates(z).amax((1,2)),
                        (y-x).abs().mean((1,2))),1)


def interaction(a,b):
    return torch.stack((gates(a).sum(1),gates(b).sum(2)),2)


def correct(pred,y):
    return (pred-y).abs().amax(-1).le(.1).float().mean(1)


def plan(m,a,b,merge):
    first,second = m.coefficients(a),m.coefficients(b)
    serial = torch.where(~merge)[0]
    return torch.where(merge[:,None,None],first+second,first),second[serial],serial


def execute_plan(m,prepared,q):
    first,second,serial = prepared
    result = m.execute(first,q)
    if len(serial):
        result[serial] = m.execute(second,result[serial])
    return result


def decisions(m,seed,held):
    n = 2048
    x,y,q,t,r = episode(n,8,seed,held,"cuda")
    g = torch.Generator(device="cuda").manual_seed(seed+50000)
    noisy = y+torch.randn(y.shape,device="cuda",generator=g)*torch.rand(n,1,1,device="cuda",generator=g)*.2
    slot = m.induce(x,noisy)
    valid = correct(m.apply_slot(slot,q),t) >= .9
    a = m.induce(x,y)
    bx,by,_,_,br = episode(n,8,seed+20000,held,"cuda")
    b = m.induce(bx,by)
    first,second = m.apply_slot(a,q),m.apply_slot(b,q)
    sequential = m.apply_slot(b,first)
    merged = first+second-q
    target = transform(br,t)
    return (features(m,x,noisy,slot),valid.float(),interaction(a,b),
            (correct(merged,sequential)>=.95).float(),sequential,merged,target,a,b,q)


def binary(logits,labels):
    hit = logits.ge(0) == labels.bool()
    return dict(accuracy=float(hit.float().mean()),positive=float(labels.mean()),
                balanced=float((hit[labels==0].float().mean()+hit[labels==1].float().mean())/2))


def compatibility(net, p, pooling):
    z = net(p).squeeze(-1)
    if pooling == "sum":
        return z.sum(1)
    if pooling == "min":
        return z.amin(1)
    raise ValueError(pooling)


def probe(m,seed,pooling):
    torch.manual_seed(seed)
    trust = nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,1)).cuda()
    decide = nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,1)).cuda()
    opt = torch.optim.AdamW([*trust.parameters(),*decide.parameters()],lr=.01)
    f,v,p,c,*_ = decisions(m,seed*10000+4500,False)
    for _ in range(1200):
        i = torch.randint(len(v),(256,),device="cuda")
        loss = F.binary_cross_entropy_with_logits(trust(f[i]).flatten(),v[i])
        loss += F.binary_cross_entropy_with_logits(compatibility(decide,p[i],pooling),c[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result = {}
    with torch.no_grad():
        for name,key in (("test",910091),("confirm",951137)):
            f,v,p,c,seq,merged,target,a,b,q = decisions(m,key,True)
            logits = compatibility(decide,p,pooling)
            merge = logits >= 0
            chosen = execute_plan(m,plan(m,a,b,merge),q)
            torch.testing.assert_close(chosen,torch.where(merge[:,None,None],merged,seq),
                                       rtol=1e-4,atol=1e-5)
            result[name] = dict(valid=binary(trust(f).flatten(),v),compatible=binary(logits,c),
                                merge_rate=float(merge.float().mean()),sequential=score(seq,target),
                                merged=score(merged,target),chosen=score(chosen,target))
    return result, (trust.state_dict(),decide.state_dict())


def least_squares(x,y,q):
    # Privileged control: select a source feature per output by demonstration error.
    design = torch.stack((x,x.square()),-1).transpose(1,2).cpu().double()
    residual = (y-x).cpu().double()[:,None].expand(-1,4,-1,-1)
    w = torch.linalg.lstsq(design,residual).solution
    chosen = (design@w-residual).square().sum(2).argmin(1)
    mask = F.one_hot(chosen,4).transpose(1,2)
    query = torch.stack((q,q.square()),-1).transpose(1,2)
    return q + ((query @ w.to(q))*mask.to(q)[:,:,None]).sum(1)


@torch.no_grad()
def evaluate(m):
    results = {}
    xs,ys,q,t,rule = episode(1024,32,900011,True,"cuda")
    for shots in (2,4,8,16,32):
        x,y = xs[:,:shots],ys[:,:shots]
        z = m.induce(x,y)
        results[str(shots)] = score(m.apply_slot(z,q),t)
        if shots == 8:
            base = m.apply_slot(z,q)
            donor = transform(rule.roll(1,0),q)
            results["identity"] = score(q,t)
            results["shuffled"] = score(m.apply_slot(m.induce(x,y.roll(1,1)),q),t)
            results["swap"] = intervention(m.apply_slot(z.roll(1,0),q),t,donor)
            results["unchanged"] = intervention(base,t,donor)
            results["inverse"] = score(2*t-m.apply_slot(z,t),q)
            if m.kind == "edges":
                edge = gates(z).flatten(1).argmax(1)
                results["edge"] = float((edge == 4*rule[:,0]+rule[:,1]).float().mean())
                results["known_basis"] = score(least_squares(x,y,q),t)
            g = torch.Generator(device="cuda").manual_seed(920194)
            error = torch.randn(y.shape,device="cuda",generator=g)
            dense = torch.randn(len(y),4,4,device="cuda",generator=g)
            for s in (.01,.05,.1):
                results[f"noise{s}"] = score(m.apply_slot(m.induce(x,y+s*error),q),t)
                results[f"dense{s}"] = score(m.apply_slot(m.induce(x,y+s*(x@dense)),q),t+s*(q@dense))
    for label,held,family in (("iid",False,"quadratic"),("sine",True,"sine"),
                              ("oscillatory",True,"oscillatory")):
        x,y,q,t,_ = episode(1024,8,90211,held,"cuda",family)
        results[label] = score(m.apply_slot(m.induce(x,y),q),t)
    return results


def views(data,seed):
    a, labels, splits = data["audio"]
    def audio(indices):
        idx = torch.tensor(indices,device=a.device)
        idx = idx[labels[idx]<7]
        return a[idx],labels[idx]
    sound = adapter(*(audio(ids) for ids in splits[seed]),seed)
    image = adapter(*((data[k][0].float()/255,data[k][1]) for k in ("train","t10k")),seed)
    x,y,q,t,_ = digit_tasks(512,8,99312,"cuda")
    evidence = {"clean":(x,y,q)}
    for name,(pred,truth,_) in (("image",image),("sound",sound)):
        def encode(v, key):
            ids = (v*3+3).round().long()
            return (symbols(pred,truth,F.one_hot(ids,7),key).argmax(-1).float()-3)/3
        evidence[name] = encode(x,871),encode(y,872),encode(q,873)
    return evidence,t,dict(image=image[2],sound=sound[2])


@torch.no_grad()
def transfer(m, evidence, target):
    results = {}
    for src,(x,y,_) in evidence.items():
        z = m.induce(x,y)
        for dst,(_,_,q) in evidence.items():
            if src == dst and src != "clean":
                continue
            results[f"{src}-{dst}"] = score(m.apply_slot(z,q),target)
            results[f"{src}-{dst}-swapped"] = score(m.apply_slot(z.roll(1,0),q),target)
    return results


def run(weights,inputs,output):
    output.mkdir(parents=True)
    data = torch.load(inputs,map_location="cuda",weights_only=True)
    for seed in SEEDS:
        evidence,t,quality = views(data,seed)
        for kind in ("edges","pooled"):
            m = Generator(kind).cuda().eval().requires_grad_(False)
            tag = f"{seed}-{kind}"
            m.load_state_dict(torch.load(weights/f"{tag}.pt",weights_only=True))
            stats = evaluate(m)
            stats["adapter"] = quality
            stats["transfer"] = transfer(m,evidence,t)
            if kind == "edges":
                for pooling in ("min","sum"):
                    stats[pooling], heads = probe(m,seed,pooling)
                    torch.save(heads,output/f"{tag}-{pooling}.pt")
            (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
            print(tag,stats["8"],stats["transfer"]["image-sound"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","inputs","output"):
        parser.add_argument(name,type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
