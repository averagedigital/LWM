"""Paired classification controls at a common core matrix multiplication budget."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from loops.domains import audio_split, normalize
from loops.reasoning import SEEDS

KINDS = ("mlp","transformer","perceiver","transition","operator")
# Epochs, physical batch size.
SCHEDULE = {"text":(5,512),"image":(16,512),"numbers":(4,1024),"audio":(80,128),
            "video":(20,512),"speech":(20,512),"joint":(20,512),"aligned":(20,512)}


def costs(kind):
    # Count multiply and add separately. Shared adapters and heads are excluded.
    d = 32
    cross = 24*d*d+2*4*8*d
    def block(n,ff):
        return 4*n*d*d+2*n*n*d+2*n*d*ff
    macs = {"mlp":384*320,"transformer":block(8,168),
            "perceiver":cross+block(4,304),
            "transition":2*(cross+4*(8*d*d+4*d)+2*4*4*d),
            "operator":2*(cross+4*3*d*88+4*d*12+2*4*4*d)}
    return 2*macs[kind]


class Reader(nn.Module):
    def __init__(self,kind,dims,classes,*,aligned=False):
        super().__init__()
        self.kind = kind
        self.aligned = aligned
        self.inputs = nn.ModuleList(nn.Linear(d,32) if d else nn.Embedding(32768,32,padding_idx=0)
                                    for d in dims)
        self.pos = nn.Parameter(torch.randn(8,32)*.1)
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128,sum(classes))
        if kind=="mlp":
            self.net = nn.Sequential(nn.Linear(256,320),nn.GELU(),nn.Linear(320,128))
        elif kind=="transformer":
            self.net = nn.TransformerEncoderLayer(32,4,168,dropout=0.,batch_first=True)
        elif kind=="transition":
            self.net = Transition(32,4)
        elif kind in ("perceiver","operator"):
            self.slots = nn.Parameter(torch.randn(4,32)*.2)
            self.read = nn.MultiheadAttention(32,4,batch_first=True)
            if kind=="perceiver":
                self.net = nn.TransformerEncoderLayer(32,4,304,dropout=0.,batch_first=True)
            else:
                self.net = nn.Sequential(nn.Linear(32,88),nn.GELU(),nn.Linear(88,64))
                self.basis = nn.Parameter(torch.randn(2,12)*.4)
                self.coeff = nn.Parameter(torch.randn(12)*.2)
        else:
            raise ValueError(kind)

    def forward(self,xs):
        streams = []
        bins = 8 if self.aligned else 8//len(xs)
        for project,x in zip(self.inputs,xs,strict=True):
            z = F.gelu(project(x))
            streams.append(F.adaptive_avg_pool1d(z.transpose(1,2),bins).transpose(1,2))
        merged = torch.stack(streams).mean(0) if self.aligned else torch.cat(streams,1)
        x = self.norm(merged+self.pos)
        if self.kind=="mlp":
            h = self.net(x.flatten(1))
        elif self.kind=="transformer":
            h = self.net(x).reshape(len(x),4,2,32).mean(2)
        elif self.kind=="transition":
            h = self.net.seed.expand(len(x),-1,-1)
            for _ in range(2):
                h = self.net.advance(x,h,False)[0]
        else:
            h = self.slots.expand(len(x),-1,-1)
            if self.kind=="perceiver":
                h = self.net(self.read(h,x,x,need_weights=False)[0])
            else:
                for _ in range(2):
                    z = h+self.read(h,x,x,need_weights=False)[0]
                    route = (z@z.transpose(1,2)/32**.5).softmax(-1)
                    value,gate = self.net(route@z).chunk(2,-1)
                    features = (8*value.unsqueeze(-1)*self.basis[0]+3*self.basis[1]).sin()
                    h = z+gate.sigmoid()*(features@self.coeff)
        return self.head(h.flatten(1))


def dataset(root,task,fold=None):
    name = "grid" if task in ("video","speech","joint","aligned") else task
    xs,y,split = torch.load(root/f"{name}.pt",weights_only=True,map_location="cpu")
    if task=="video":
        xs = xs[:1]
    if task=="speech":
        xs = xs[1:]
    if task=="audio":
        train,test = audio_split(split[:,0],split[:,1],fold)
    else:
        train,test = torch.where(split==0)[0],torch.where(split==1)[0]
    classes = (y[train].amax(0)+1).tolist()
    if (y.amax(0)>=torch.tensor(classes)).any():
        raise ValueError("unseen label")
    inputs = []
    for a in xs:
        if a.is_floating_point():
            a = normalize(a,train)
        inputs.append(a.cuda())
    return inputs,y.cuda(),classes,[train.cuda(),test.cuda()]


def perturb(xs,action):
    v,s = xs
    if action=="reverse_video":
        return [v.flip(1),s]
    if action=="mute":
        return [v,torch.zeros_like(s)]
    if action=="blind":
        return [torch.zeros_like(v),s]
    raise ValueError(action)


@torch.no_grad()
def measure(m,xs,y,classes,test,swap=-1,action=None):
    m.eval()
    preds = []
    for i,ids in enumerate(test.split(512)):
        inputs = [x[test.roll(len(test)//2)[i*512:i*512+len(ids)]] if j==swap else x[ids]
                  for j,x in enumerate(xs)]
        if action:
            inputs = perturb(inputs,action)
        logits = m(inputs).split(classes,1)
        preds.append(torch.stack([z.argmax(1) for z in logits],1))
    hits = torch.cat(preds)==y[test]
    return dict(exact=float(hits.all(1).float().mean()),mean=float(hits.float().mean()),
                parts=hits.float().mean(0).tolist())


def run(root,output,tasks):
    output.mkdir(parents=True)
    jobs = [(t,f) for t in tasks for f in (range(1,6) if t=="audio" else [None])]
    for task,fold in jobs:
        xs,y,classes,(train,test) = dataset(root,task,fold)
        dims = [x.size(2) if x.ndim==3 else 0 for x in xs]
        epochs,batch = SCHEDULE[task]
        for seed in SEEDS:
            for kind in KINDS:
                torch.manual_seed(seed)
                m = Reader(kind,dims,classes,aligned=task=="aligned").cuda()
                opt = torch.optim.AdamW(m.parameters(),lr=.002)
                schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
                g = torch.Generator(device="cuda").manual_seed(seed)
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(epochs):
                    for ids in train[torch.randperm(len(train),device="cuda",generator=g)].split(batch):
                        out = m([x[ids] for x in xs]).split(classes,1)
                        loss = sum(F.cross_entropy(z,y[ids,j]) for j,z in enumerate(out))/len(classes)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                        opt.step()
                    schedule.step()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                stats = dict(seconds=perf_counter()-start,flops=costs(kind),train=len(train),
                             test=len(test),params=sum(p.numel() for p in m.parameters()),
                             result=measure(m,xs,y,classes,test))
                if task in ("joint","aligned"):
                    for action in ("mute","blind","reverse_video"):
                        stats[action] = measure(m,xs,y,classes,test,action=action)
                    stats["swap_video"] = measure(m,xs,y,classes,test,0)
                    stats["swap_speech"] = measure(m,xs,y,classes,test,1)
                tag = f"{task}{fold or ''}-{seed}-{kind}"
                (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
                torch.save(m.state_dict(),output/f"{tag}.pt")
                print(tag,stats["seconds"],stats["result"]["exact"],flush=True)
        del xs,y


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("tasks",nargs="+",choices=SCHEDULE)
    torch.set_num_threads(3)
    run(**vars(parser.parse_args()))
