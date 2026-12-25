"""One observation among eight and frozen transfer of graph opcodes."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.reasoning import Block, SEEDS, examples


def prepare_inputs(folder, output):
    from transfer.matrix import audio_data, group_split
    from vision.data import read
    audio, labels, speakers = audio_data(folder/"digits.zip")
    data = {"audio": (audio.flatten(1), labels, {s: group_split(speakers,s) for s in SEEDS})}
    for split, n in [("train",60000),("t10k",10000)]:
        x,y = read(folder/"mnist",split,n)
        data[split] = x[y<7].flatten(1).mul(255).byte(), y[y<7]
    torch.save(data,output)


def hidden(n, depth, seed, device):
    g = torch.Generator().manual_seed(seed)
    values = torch.randint(2,(n,8),generator=g)
    order = torch.rand(n,depth+1,8,generator=g).argsort(2)
    positions = torch.rand(n,8*(depth+1),generator=g).argsort(1)
    chains = positions.view(n,depth+1,8).gather(2,order)
    candidates = positions[:,:8]
    row = torch.arange(n)
    edges = torch.zeros_like(positions)
    edges[row[:,None,None],chains[:,1:]] = chains[:,:-1]
    edges[row[:,None],candidates] = candidates
    x = F.one_hot(torch.full_like(positions,2),7).float()
    x[row[:,None],candidates] = torch.tensor([.5,.5,0,0,0,0,0])
    oracle = order[:,0,0]
    return tuple(v.to(device) for v in (x,edges[...,None].repeat(1,1,2),chains[:,-1,0],
                                         candidates,values,oracle,values[row,oracle]))


def reveal(x, candidates, values, choice):
    row = torch.arange(len(x),device=x.device)
    out = x.clone()
    out[row,candidates[row,choice]] = F.one_hot(values[row,choice],7).float()
    return out


def symbols(predictions, labels, target, seed):
    g = torch.Generator(device=labels.device).manual_seed(seed)
    draws = []
    for i in range(7):
        group = torch.where(labels==i)[0]
        if not len(group):
            raise ValueError("missing observation class")
        draws.append(group[torch.randint(len(group),target.shape[:-1],device=labels.device,generator=g)])
    index = torch.stack(draws,-1).gather(-1,target.argmax(-1,keepdim=True)).squeeze(-1)
    return predictions[index]


def adapter(train, test, seed):
    torch.manual_seed(seed)
    x,y = train
    avg, std = x.mean(0), x.std(0).clamp_min(.01)
    x = (x-avg)/std
    m = nn.Sequential(nn.Linear(x.size(-1),128),nn.GELU(),nn.Linear(128,7)).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    for _ in range(400):
        idx = torch.randint(len(x),(128,),device=x.device)
        loss = F.cross_entropy(m(x[idx]),y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = m((test[0]-avg)/std).argmax(1)
    return F.one_hot(pred,7).float(),test[1],float((pred==test[1]).float().mean())


def acquisition(m, image, sound):
    x,e,q,c,v,oracle,y = hidden(2048,8,701201,"cuda")
    row = torch.arange(len(x),device=x.device)
    z,_ = m(x.requires_grad_(),e,8,8)
    margin = z[-1,row,q,1]-z[-1,row,q,0]
    grad = torch.autograd.grad(margin.sum(),x)[0][row[:,None],c]
    choose = (grad[...,1]-grad[...,0]).abs().argmax(1)
    x = x.detach()
    g = torch.Generator(device=x.device).manual_seed(307)
    choices = dict(random=torch.randint(8,oracle.shape,generator=g,device=x.device),
                   fixed=torch.zeros_like(oracle),active=choose,oracle=oracle)
    stats = {}
    full = x.clone()
    full[row[:,None],c] = F.one_hot(v,7).float()
    def accuracy(inputs):
        scores,_ = m(inputs,e,8,8)
        return float((scores[-1,row,q].argmax(1)==y).float().mean())
    stats["none"],stats["full"] = accuracy(x),accuracy(full)
    for name,ids in choices.items():
        stats[name] = accuracy(reveal(x,c,v,ids))
        stats[name+"_hit"] = float((ids==oracle).float().mean())
    for name,(pred,labels,_) in [("image",image),("sound",sound)]:
        values = symbols(pred,labels,F.one_hot(v,7),601).argmax(-1)
        for policy in ("active","random"):
            stats[name+"_"+policy] = accuracy(reveal(x,c,values,choices[policy]))
    return stats


def run(weights, inputs, output):
    data = torch.load(inputs,map_location="cuda",weights_only=True)
    output.mkdir(parents=True)
    for seed in SEEDS:
        a, labels, splits = data["audio"]
        def audio(ids):
            idx = torch.tensor(ids,device=a.device)
            idx = idx[labels[idx]<7]
            return a[idx],labels[idx]
        sound = adapter(*(audio(ids) for ids in splits[seed]),seed)
        image = adapter(*((data[k][0].float()/255,data[k][1]) for k in ("train","t10k")),seed)
        x,e,y,q,_ = examples(2000,8,90008,device="cuda")
        visual = symbols(*image[:2],x,702)
        speech = symbols(*sound[:2],x,703)
        mixed = torch.where(torch.arange(x.size(1),device=x.device)[None,:,None]%2==0,visual,speech)
        stats = dict(vision=image[2],audio=sound[2])
        for kind in ("random","frozen"):
            torch.manual_seed(seed)
            m = Block().cuda().eval().requires_grad_(False)
            if kind=="frozen":
                m.load_state_dict(torch.load(weights/f"{seed}-plain-adaptive-2-8.pt",weights_only=True))
                stats["acquire"] = acquisition(m,image,sound)
            row = torch.arange(len(q),device=x.device)
            for name,src in (("clean",x),("image",visual),("sound",speech),("mixed",mixed)):
                z,_ = m(src,e,8,8)
                stats[kind+"_"+name] = float((z[-1,row,q].argmax(1)==y[row,q]).float().mean())
        print(seed,stats,flush=True)
        (output/f"{seed}.json").write_text(json.dumps(stats,allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.output is None:
        prepare_inputs(args.source,args.inputs)
    else:
        run(args.source,args.inputs,args.output)
