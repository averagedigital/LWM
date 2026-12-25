"""Paired operator routing on GQA yes/no questions and GRID word partitions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from loops.real_operators import fit_program, make_solver, predict, select
from loops.reasoning import SEEDS


def pools(groups,y,test,n):
    def pool(mask):
        parts = [torch.where(mask & (groups==i) & (y==j))[0] for i in range(n) for j in range(2)]
        size = min(map(len,parts))
        if size<16:
            raise ValueError("insufficient balanced support")
        return torch.stack([p[torch.randperm(len(p),device=y.device)[:size]] for p in parts]).view(n,2,size)
    return pool(~test),pool(test)


def draw(pool,tasks,k):
    if k%2 or k>2*pool.size(-1):
        raise ValueError("need even, available sample count")
    r = torch.rand(len(tasks),2,pool.size(-1),device=tasks.device)
    return pool[tasks].gather(2,r.topk(k//2).indices).transpose(1,2).flatten(1)


class Encoder(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.word = nn.Embedding(32768,64,padding_idx=0)
        self.image = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.out = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,3),nn.Tanh())
        self.direct = nn.Linear(3,1)

    def forward(self,v,t):
        text = self.word(t).sum(1)/4
        return self.out(torch.cat((text,text*self.image(v)),1))


def load(root):
    images,records,seen = [],[],set()
    names = ["is","are","do","does"]
    for path in sorted(root.glob("*_balanced-*.pt")):
        keys,v,qa = torch.load(path,weights_only=True)
        if seen.intersection(keys) or len(keys)!=len(set(keys)):
            raise ValueError("repeated image bytes")
        seen.update(keys)
        offset = sum(map(len,images))
        images.append(v)
        records.extend((i+offset,names.index(g),q,y,path.name.startswith("val"))
                       for i,g,q,y in qa if g in names)
    ids,groups,t,y,test = (torch.tensor(a,device="cuda") for a in zip(*records))
    return torch.cat(images).cuda(),ids,groups,t,y,test


def encode(data,seed):
    v,ids,groups,t,y,test = data
    torch.manual_seed(seed)
    m = Encoder(v.size(1)).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    train = torch.where(~test & (ids%5!=0))[0]
    for _ in range(6):
        for ix in train[torch.randperm(len(train),device="cuda")].split(512):
            out = m.direct(m(v[ids[ix]],t[ix])).flatten()
            loss = F.binary_cross_entropy_with_logits(out,y[ix].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        def features(index,words):
            return torch.cat([m(v[index[i]],words[i]) for i in torch.arange(len(y),device="cuda").split(1024)])
        z = features(ids,t)
        swapped = ids.clone()
        swapped[test] = ids[test].roll(int(test.sum())//2)
        words = t.clone()
        words[test] = t[test].roll(int(test.sum())//2,0)
        return z,features(swapped,t),features(ids,words),m.direct(z).flatten(),m


def accuracy(pred,y):
    return ((pred>0)==(y>0)).float().mean(-1)


def candidates(m,bank,x,y,q):
    # Score the bank and estimate generalization on the last four initial examples.
    k = 8
    probe = x[:,4:k]
    n = len(x)
    w = bank[:,None].expand(-1,n,-1,-1).flatten(0,1)
    scores = predict(m,w,x[:,:k].repeat(len(bank),1,1)).view(len(bank),n,k)
    errors = (scores-y[None,:,:k]).square()
    idx = errors.mean(2).argmin(0)
    held = errors[:,:,:4].mean(2).argmin(0)
    old = scores[held,torch.arange(n,device=x.device),4:]
    new = predict(m,fit_program(m,x[:,:4],y[:,:4]),probe)
    def quality(p):
        return torch.stack((accuracy(p,y[:,4:k]),(p-y[:,4:k]).square().mean(1),p.abs().mean(1)),1)
    info = torch.cat((quality(old),quality(new)),1)
    choices = (bank[idx],fit_program(m,x[:,:k],y[:,:k]),fit_program(m,x,y))
    return info,torch.stack([predict(m,a,q) for a in choices],1),idx


def episodes(z,y,support,query,n):
    tasks = torch.randint(len(support),(n,),device=z.device)
    a,b = draw(support,tasks,24),draw(query,tasks,32)
    sign = (torch.randint(2,(n,1),device=z.device)*2-1)
    return z[a],sign*y[a],z[b],sign*y[b]


def train(kind,seed,z,y,support,query):
    torch.manual_seed(seed)
    m = make_solver(kind).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.001)
    torch.manual_seed(seed+100)
    for i in range(300):
        x,a,q,b = episodes(z,y,support,query,32)
        k = 8 if i%2 else 24
        out = predict(m,fit_program(m,x[:,:k],a[:,:k]),q)
        loss = F.softplus(-out*b).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite solver loss")
    return m.eval()


def controller(m,bank,z,y,support,query,seed):
    torch.manual_seed(seed+200)
    with torch.no_grad():
        examples = []
        for _ in range(32):
            x,a,q,b = episodes(z,y,support,query,64)
            info,p,_ = candidates(m,bank,x,a,q)
            examples.append((info,accuracy(p,b[:,None])))
        features,reward = [torch.cat(a) for a in zip(*examples)]
    policy = nn.Sequential(nn.Linear(6,16),nn.GELU(),nn.Linear(16,3)).cuda()
    opt = torch.optim.AdamW(policy.parameters(),lr=.01)
    for _ in range(200):
        loss = F.mse_loss(policy(features),reward)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return policy


@torch.no_grad()
def evaluate(m,policy,bank,z,y,support,query,seed,controls):
    torch.manual_seed(seed+300)
    tasks = torch.arange(len(support),device=z.device).repeat(64)
    ids = draw(support,tasks,24)
    test = draw(query,tasks,32)
    x,a,q,b = z[ids],y[ids],z[test],y[test]
    info,p,idx = candidates(m,bank,x,a,q)
    scores = policy(info)-z.new_tensor([0.,.005,.02])
    result = dict(actions=scores.argmax(1).bincount(minlength=3).tolist(),
                  oracle=float(accuracy(p,b[:,None]).amax(1).mean()))
    def report(key,pred):
        result[key] = float(accuracy(pred,b).mean())
    for i,name in enumerate(("memory","create","observe")):
        report(name,p[:,i])
    report("controller",select(scores,p))
    report("wrong",predict(m,bank[idx^1],q))
    for name,value in controls.items():
        if value.ndim==1:
            report(name,value[test])
        else:
            report(name,predict(m,bank[idx],value[test]))
    result["retention"] = []
    for k in range(1,len(support)+1):
        _,answers,_ = candidates(m,bank[:2*k],x,a,q)
        result["retention"].append(accuracy(answers[:,0],b).view(-1,len(support)).mean(0).tolist())
    return result


def run_one(output,tag,kind,seed,z,y,groups,held,test,controls):
    torch.manual_seed(seed)
    # Reserve separate support rows for fitting the bank.
    ids = torch.where(~test)[0]
    support,query = [ids[p] for p in pools(groups[ids],y[ids],held[ids],4)]
    _,evaluation = pools(groups,y,test,4)
    y = y.float()*2-1
    bank_pool, support = support.split([support.size(2)//3,support.size(2)-support.size(2)//3],2)
    torch.cuda.synchronize()
    start = perf_counter()
    m = train(kind,seed,z,y,support,query)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    with torch.no_grad():
        demo = draw(bank_pool,torch.arange(4,device=z.device),32)
        w = fit_program(m,z[demo],y[demo])
        bank = torch.stack((w,-w),1).flatten(0,1)
    policy = controller(m,bank,z,y,support,query,seed)
    result = evaluate(m,policy,bank,z,y,support,evaluation,seed,controls)
    result.update(seconds=elapsed,params=sum(p.numel() for p in m.parameters()),
                  examples=int(test.sum()),pool_per_class=evaluation.size(-1))
    path = output/f"{tag}-{seed}-{kind}"
    torch.save((m.state_dict(),policy.state_dict(),bank),path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(result,allow_nan=False))
    print(path,result["controller"],result["actions"],flush=True)
    return m,bank


def pairs(ids,mask):
    index = torch.where(mask)[0]
    keys = ids[index]
    starts = torch.where(keys[1:]!=keys[:-1])[0]+1
    starts = torch.cat((keys.new_zeros(1),starts,keys.new_tensor([len(keys)])))
    first = starts[:-1][starts.diff()>=2]
    return torch.stack((index[first],index[first+1]),1)


@torch.no_grad()
def compose(m,bank,z,y,ids,groups,test,direct,seed):
    # First two binary questions per scene. Bind their scores with an induced conjunction.
    train = pairs(ids,~test & (ids%5==0))
    val = pairs(ids,test)
    torch.manual_seed(seed+400)
    def balanced(pair,count):
        labels = y[pair].bool().all(1)
        ix = [torch.where(labels==v)[0] for v in (False,True)]
        k = min(count,*map(len,ix))
        return pair[torch.cat([a[torch.randperm(len(a),device=z.device)[:k]] for a in ix])]
    support = torch.stack([balanced(train,12) for _ in range(32)])
    query = balanced(val,len(val))
    def scores(pair):
        ix = pair.flatten()
        pred = predict(m,bank[2*groups[ix]],z[ix,None])
        return pred.reshape(pair.shape)
    a = y[support].bool().all(2).float()*2-1
    b = y[query].bool().all(1).float()*2-1
    w = fit_program(m,scores(support),a)
    q = scores(query)
    pred = predict(m,w,q.expand(len(w),-1,-1))
    shuffled = q.clone()
    shuffled[:,1] = q[torch.randperm(len(q),device=q.device),1]
    wrong = predict(m,w,shuffled.expand(len(w),-1,-1))
    return dict(pairs=len(query),composed=float(accuracy(pred,b).mean()),
                swap_second=float(accuracy(wrong,b).mean()),
                threshold=float(accuracy(q.amin(1),b)),
                direct=float(accuracy(direct[query].amin(1),b)))


def run(root,output):
    output.mkdir(parents=True)
    data = load(root)
    v,ids,groups,t,y,test = data
    print(len(v),len(y),test.sum().item(),flush=True)
    for seed in SEEDS:
        z,image,text,direct,encoder = encode(data,seed)
        torch.save(encoder.state_dict(),output/f"encoder-{seed}.pt")
        for kind in ("shared","transformer","dense"):
            m,bank = run_one(output,"gqa",kind,seed,z,y,groups,ids%5==0,test,
                    dict(swap_image=image,swap_text=text,direct=direct))
            results = compose(m,bank,z,y,ids,groups,test,direct,seed)
            (output/f"pairs-{seed}-{kind}.json").write_text(json.dumps(results,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    run(**vars(parser.parse_args()))
