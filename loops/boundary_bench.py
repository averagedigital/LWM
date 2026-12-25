"""Training and evaluation of learned boundaries on signed residual operators."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from loops.boundaries import Controller, analytical, generate, run_slots, stream, teacher
from loops.operator_bench import score
from loops.reasoning import SEEDS


def uniform(ops, lengths):
    i = torch.arange(ops.size(1),device=ops.device)
    idx = (i*lengths[:,None])//ops.size(1)
    return torch.zeros_like(ops).scatter_add_(1,idx[:,:,None,None].expand_as(ops),ops)


@torch.no_grad()
def evaluate(ops,x,y,activation,policy,budget):
    slots,n,_ = stream(ops,policy,budget)
    pred = run_slots(slots,n,x,activation)
    ref = run_slots(uniform(ops,n),n,x,activation)
    return dict(**score(pred,y),mean=float(n.float().mean()),maximum=int(n.max()),
                uniform=score(ref,y)["accuracy"],histogram=n.bincount().tolist())


def relabel(p, generator):
    order = torch.rand(len(p),4,device=p.device,generator=generator).argsort(1)
    perm = (order[:,:,None]*4+order[:,None,:]).flatten(1)
    return p.gather(2,perm[:,None].expand_as(p))


def imitate(m, p, labels, seed, mode):
    opt = torch.optim.AdamW(m.parameters(),lr=.004)
    gen = torch.Generator(device=p.device).manual_seed(seed)
    aug = torch.Generator(device=p.device).manual_seed(seed+500)
    for _ in range(1600):
        idx = torch.randint(len(p),(256,),generator=gen,device=p.device)
        batch = p[idx]
        if mode == "local":
            parts = m.local(batch)
            pred = m.net(parts).squeeze(-1)
            target = parts.prod(-1).gt(1e-4).float()
        else:
            pred = m(relabel(batch,aug) if mode == "augment" else batch)
            target = labels[idx].float()
        loss = F.binary_cross_entropy_with_logits(pred,target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def reinforce(m, ops, seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=.003)
    for _ in range(800):
        batch = ops[torch.randint(len(ops),(256,),device=ops.device)]
        slots,n,logp = stream(batch,m,sample=True)
        x = torch.rand(256,8,4,device=ops.device)*2-1
        y = run_slots(batch,torch.full_like(n,8),x,"tanh")
        pred = run_slots(slots,n,x,"tanh")
        hit = (pred-y).abs().amax(-1).le(.1).float().mean(1)
        reward = hit-.05*n
        loss = -((reward-reward.mean())*logp).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()


@torch.no_grad()
def latency(policy,ops,x):
    samples = []
    for i in range(15):
        torch.cuda.synchronize()
        start = perf_counter()
        slots,n,_ = stream(ops,policy,ops.size(1)//2)
        run_slots(slots,n,x,"tanh")
        torch.cuda.synchronize()
        if i >= 3:
            samples.append(1000*(perf_counter()-start))
    return median(samples)


def branching(n, depth, seed):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(4,(n,depth),generator=g)
    dst = (src+torch.randint(1,4,src.shape,generator=g))%4
    strength = torch.randint(4,src.shape,generator=g).float()-1.5
    return (F.one_hot(4*src+dst,16)*strength[...,None]).view(n,depth,4,4)


def test_sets():
    for d,novel,fn in [(d,False,"tanh") for d in (8,16,64,128,256)] + [
            (16,False,"sin"),(16,True,"tanh"),(16,True,"sin"),(256,True,"sin")]:
        ops = generate(512,d,715000+d,True,novel).cuda()
        x = torch.rand(512,32,4,generator=torch.Generator().manual_seed(716000+d)).cuda()*2-1
        y = run_slots(ops,torch.full((512,),d,device="cuda"),x,fn)
        yield f"{d}-{fn}-{'new' if novel else 'old'}", (ops,x,y,fn)

    for d in (16,256):
        ops = branching(512,d,717000+d).cuda()
        x = torch.rand(512,32,4,generator=torch.Generator().manual_seed(718000+d)).cuda()*2-1
        y = run_slots(ops,torch.full((512,),d,device="cuda"),x,"sin")
        yield f"{d}-sin-branch", (ops,x,y,"sin")


@torch.no_grad()
def classify(policy,ops):
    pairs, labels = teacher(ops)
    hits = policy(pairs.flatten(0,1)).view_as(labels)>0
    return dict(pair=float((hits[:,0]==labels[:,0]).float().mean()),
                agreement=float((hits==labels).float().mean()),
                recall=float(hits[labels].float().mean()),
                false_cut=float(hits[~labels].float().mean()))


def support_policy(model):
    """Expose the signed support to the planner, retaining full execution weights."""
    return lambda p: model(p.sign().float())


def confirmation_sets(device):
    for d in (16,256):
        x = torch.rand(512,32,4,generator=torch.Generator().manual_seed(850000+d)).to(device)*2-1
        raw = branching(512,d,830000+d).to(device)
        reverse = generate(512,d,840000+d,True,True).to(device)
        for name,ops in (("reverse",reverse),("unit",raw.sign()),("scaled",raw)):
            y = run_slots(ops,torch.full((512,),d,device=device),x,"sin")
            yield f"{name}{d}",(ops,x,y,"sin")


@torch.no_grad()
def precision_probe(output):
    results = {}
    for name,(ops,x,_,fn) in confirmation_sets("cpu"):
        if not name.startswith("scaled"):
            continue
        for dtype in (torch.float32,torch.float64):
            a,b = ops.to(dtype),x.to(dtype)
            ref = run_slots(a,torch.full((len(a),),a.size(1)),b,fn)
            for seed in range(51,56):
                model = Controller("smooth").eval()
                model.load_state_dict(torch.load(output/f"{seed}.pt",map_location="cpu",weights_only=True))
                values = {}
                for key,policy in (("original",lambda p: model(p.float())),("support",support_policy(model))):
                    slots,n,_ = stream(a,policy)
                    values[key] = dict(**score(run_slots(slots,n,b,fn),ref),slots=float(n.float().mean()))
                results[f"{name}-{dtype}-{seed}"] = values
    (output/"precision.json").write_text(json.dumps(results,allow_nan=False))


def confirm(output):
    output.mkdir(parents=True)
    tests = dict(confirmation_sets("cuda"))
    for seed in range(51,56):
        torch.manual_seed(seed)
        m = Controller("smooth").cuda()
        reinforce(m,generate(8192,8,seed*10000+7500,False,False).cuda(),seed)
        m.eval().requires_grad_(False)
        results = {k:evaluate(*v,m,None) for k,v in tests.items()}
        (output/f"{seed}.json").write_text(json.dumps(results,allow_nan=False))
        torch.save(m.state_dict(),output/f"{seed}.pt")
    precision_probe(output)


def run(output, transfer):
    output.mkdir(parents=True)
    tests = dict(test_sets())
    references = {k:evaluate(*v,analytical,None) for k,v in tests.items()}
    (output/"teacher.json").write_text(json.dumps(references,allow_nan=False))
    for seed in SEEDS:
        train = generate(8192,8,seed*10000+7500,False,False).cuda()
        pairs,labels = teacher(train)
        kinds = ("mlp-augment","gru-augment","transformer-augment","shared-local") if transfer else (
            "mlp","gru","transformer","shared","smooth","shared-warm","shared-scratch",
            "smooth-warm","smooth-scratch","mlp-warm","mlp-scratch")
        for kind in kinds:
            torch.manual_seed(seed)
            architecture, _, mode = kind.partition("-")
            m = Controller(architecture).cuda()
            if mode in ("scratch","warm"):
                if mode == "warm":
                    m.load_state_dict(torch.load(output/f"{seed}-{architecture}.pt",weights_only=True))
                reinforce(m,train,seed)
            else:
                imitate(m,pairs.flatten(0,1),labels.flatten(),seed,mode)
            m.eval().requires_grad_(False)
            stats = {"params":sum(p.numel() for p in m.parameters())}
            for k,v in tests.items():
                stats[k] = {"free":evaluate(*v,m,None)}
                if k.startswith("16-"):
                    stats[k]["classification"] = classify(m,v[0])
                if k in ("16-tanh-old","256-tanh-old","16-tanh-new"):
                    stats[k]["fixed"] = evaluate(*v,m,v[0].size(1)//2)
                if k == "16-tanh-old":
                    stats[k]["ms"] = latency(m,*v[:2])
            tag = f"{seed}-{kind}"
            torch.save(m.state_dict(), output/f"{tag}.pt")
            (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
            print(tag, [(k,round(stats[k]["free"]["accuracy"],3),
                         round(stats[k]["free"]["mean"],2)) for k in tests], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    torch.set_num_threads(2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--transfer",action="store_true")
    mode.add_argument("--confirm",action="store_true")
    args = parser.parse_args()
    if args.confirm:
        confirm(args.output)
    else:
        run(args.output,args.transfer)
