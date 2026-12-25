"""GRID reliability and frozen speech program transfer to silent video."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.real_bench import run_one
from loops.reasoning import SEEDS
from loops.tournament import dataset, Reader, SCHEDULE


def degrade(x,width):
    if not 0<=width<=x.size(1):
        raise ValueError(width)
    out = x.clone()
    start = (x.size(1)-width)//2
    out[:,start:start+width] = 0
    return out


def fuse(audio,video,weight):
    return audio*weight+video*(1-weight)


def partitions(z,y,test):
    # Four four-way words, each split into two pairs. All channels use the same label order.
    words = [0,1,2,5]
    x = z[:,words,:4].transpose(0,1).flatten(0,1).softmax(-1)
    target = (y[:,words].T.flatten()>=2).long()
    group = torch.arange(4,device=z.device).repeat_interleave(len(z))
    ids = torch.arange(len(z),device=z.device).repeat(4)
    return x,target,group,ids%5==0,torch.isin(ids,test)


def pack(m,x,classes):
    logits = torch.cat([m([a]) for a in x.split(512)])
    return torch.stack([F.pad(a,(0,max(classes)-a.size(1)),value=-100.)
                        for a in logits.split(classes,1)],1)


def reliability(a,v):
    def confidence(x):
        p = x.softmax(-1)
        return torch.stack((p.amax(-1),-(p*x.log_softmax(-1)).sum(-1)),2)
    return torch.cat((confidence(a),confidence(v),
                      (a.softmax(-1)*v.softmax(-1)).sum(-1,keepdim=True)),2)


def calibrate(audio,video,y,train,test,seed,output):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(5,24),nn.GELU(),nn.Linear(24,1),nn.Sigmoid()).to(y.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.01)
    for i in range(600):
        ids = train[torch.randint(len(train),(256,),device=y.device)]
        a,v = audio[(0,8,24)[i%3]][ids],video[(0,12)[i%2]][ids]
        w = net(reliability(a,v))
        loss = F.cross_entropy(fuse(a,v,w).flatten(0,1),y[ids].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(net.state_dict(),output/f"gate-{seed}.pt")
    def score(p):
        hit = p.argmax(-1)==y[test]
        return [float(hit.float().mean()),float(hit.all(1).float().mean())]
    stats = {}
    with torch.no_grad():
        for width in (0,16):
            for mode in ("clean","masked","wrong"):
                a = audio[width][test]
                v = video[16 if mode=="masked" else 0][test]
                if mode=="wrong":
                    v = v.roll(len(v)//2,0)
                w = net(reliability(a,v))
                stats[f"{width}-{mode}"] = dict(speech=score(a),video=score(v),equal=score(a+v),
                                                gate=score(fuse(a,v,w)),audio_weight=float(w.mean()))
    (output/f"gate-{seed}.json").write_text(json.dumps(stats,allow_nan=False))
    print(seed,stats["16-clean"],flush=True)


def run(root,weights,output):
    output.mkdir(parents=True)
    (v,a),y,classes,(train,test) = dataset(root,"joint")
    if classes!=[4,4,4,25,10,4]:
        raise ValueError(classes)
    for seed in SEEDS:
        def logits(task,x,widths):
            m = Reader("mlp",[x.size(2)],classes).cuda()
            m.load_state_dict(torch.load(weights/f"{task}-{seed}-mlp.pt",weights_only=True))
            with torch.no_grad():
                return {k:pack(m.eval(),degrade(x,k),classes) for k in widths}
        audio = logits("speech",a,[0,8,16,24])
        video = logits("video",v,[0,12,16])
        calibrate(audio,video,y,train,test,seed,output)
        x,target,groups,held,mask = partitions(audio[0],y,test)
        silent = partitions(video[0],y,test)[0]
        controls = dict(video=silent,video_wrong=silent.roll(2,1),
                        direct=x[:,2:].sum(1)-.5,video_direct=silent[:,2:].sum(1)-.5)
        for kind in ("shared","transformer","dense"):
            run_one(output,"speech",kind,seed,x,target,groups,held,mask,controls)


def calibration_split(train,seed):
    g = torch.Generator(device=train.device).manual_seed(seed)
    ids = train[torch.randperm(len(train),generator=g,device=train.device)]
    k = len(ids)//5
    return ids[k:],ids[:k]


def compare_calibration(root,output):
    output.mkdir(parents=True)
    for name in ("seen","reserved"):
        (output/name).mkdir()
    xs,y,split = torch.load(root/"grid.pt",map_location="cpu",weights_only=True,mmap=True)
    v,a = [x.cuda() for x in xs]
    train,test = [torch.where(split==i)[0].cuda() for i in (0,1)]
    y = y.cuda()
    classes = (y[train].amax(0)+1).tolist()
    epochs,batch = SCHEDULE["speech"]
    for seed in SEEDS:
        fit,cal = calibration_split(train,seed)
        def learn(x,widths):
            torch.manual_seed(seed)
            m = Reader("mlp",[x.size(2)],classes).cuda()
            std,mean = torch.std_mean(x[fit],dim=(0,1),correction=0)
            x = (x-mean)/std.clamp_min(1e-5)
            opt = torch.optim.AdamW(m.parameters(),lr=.002)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
            for _ in range(epochs):
                for ix in fit[torch.randperm(len(fit),device=x.device)].split(batch):
                    parts = m([x[ix]]).split(classes,1)
                    loss = sum(F.cross_entropy(p,y[ix,j]) for j,p in enumerate(parts))/len(classes)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                    opt.step()
                schedule.step()
            with torch.no_grad():
                return {k:pack(m.eval(),degrade(x,k),classes) for k in widths}
        audio = learn(a,[0,8,16,24])
        video = learn(v,[0,12,16])
        calibrate(audio,video,y,fit[:len(cal)],test,seed,output/"seen")
        calibrate(audio,video,y,cal,test,seed,output/"reserved")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","weights","output"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
