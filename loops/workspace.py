"""Induce a recurrent operator program from final input/output demonstrations."""
import torch
from torch import nn

from core.dynamic import Population

KINDS = ("dynamic","fixed","mlp","transformer","perceiver")
TASKS = ("single","pair","chain","fork","reverse","two_parent")


def episode(n, shots, seed, kind, held, device="cpu"):
    if kind not in (*TASKS,"mixed","one_source"):
        raise ValueError(kind)
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape, generator=g, device=device)
    paths = torch.tensor([[[0,1],[0,0],[0,0]], [[0,1],[1,2],[0,0]],
                          [[0,1],[1,2],[2,3]], [[0,1],[0,2],[0,3]],
                          [[2,3],[1,2],[0,1]], [[0,2],[1,2],[2,3]]],device=device)
    if kind in ("mixed","one_source"):
        index = torch.arange(n,device=device)%(len(TASKS) if kind=="mixed" else len(TASKS)-1)
    else:
        index = TASKS.index(kind)
    order = rand(n,4).argsort(1)
    edges = paths[index].expand(n,-1,-1)
    src,dst = order.gather(1,edges[:,:,0]),order.gather(1,edges[:,:,1])
    mag = .91+.18*rand(n,3) if held else .4+.49*rand(n,3)+.71*(rand(n,3)>.5)
    a = mag*torch.sign(rand(n,3)-.5)
    b = .6*rand(n,3)-.3
    q = 2*rand(n,32,4)-1
    x = 2*rand(shots,n,4).transpose(0,1)-1
    y = torch.cat((q,x),1)
    for i in range(3):
        v = y.gather(2,src[:,i,None,None].expand(-1,y.size(1),1)).squeeze(-1)
        delta = a[:,i,None]*v.tanh()+b[:,i,None]*v.square()/(1+v.square())
        y = y + delta[:,:,None]*(src[:,i]!=dst[:,i])[:,None,None]*(torch.arange(4,device=device)==dst[:,i,None])[:,None]
    return x,y[:,32:],q,y[:,:32]


def solve(features, delta):
    # Fit a local basis update for each possible source, in parallel.
    a = features.transpose(1,2)
    at = a.transpose(-1,-2)
    gram = at@a
    eye = torch.eye(a.size(-1),device=a.device,dtype=a.dtype)
    weights = torch.linalg.solve(gram+1e-4*eye, at@delta[:,None])
    error = (a@weights-delta[:,None]).square().mean(2)
    return weights,error


def selection():
    basis = torch.eye(16).reshape(8,2,16)
    singles = torch.cat((basis,torch.zeros_like(basis)),1)
    pairs = [torch.cat((basis[i],basis[j])) for i in range(8)
             for j in range(i+1,8) if i%4 != j%4]
    return torch.cat((singles,torch.stack(pairs)))


def candidates(features,delta,selector=None):
    if selector is None:
        selector = selection().to(features)
    design = features.flatten(2) @ selector.flatten(0,1).T
    weights,error = solve(design.unflatten(2,(-1,4)),delta)
    return weights,error,selector


class Workspace(nn.Module):
    def __init__(self, kind="dynamic", *, single=False):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        sel = selection()[:8] if single else selection()
        self.register_buffer("selector",sel)
        self.register_buffer("structure",torch.stack((sel[:,:,8:].sum((1,2))/2,
                                                      sel.sum((1,2))/2),1))
        self.basis = nn.Sequential(nn.Linear(1,24),nn.GELU(),nn.Linear(24,2))
        self.encode = nn.Sequential(nn.Linear(6,24),nn.GELU(),nn.Linear(24,16))
        if kind == "mlp":
            self.block = nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,16))
        elif kind == "transformer":
            self.block = nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True)
        else:
            if kind == "perceiver":
                self.latents = nn.Parameter(torch.randn(4,16)*.1)
                self.read = nn.MultiheadAttention(16,2,batch_first=True)
                self.block = nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True)
            if kind == "dynamic":
                self.population = Population(16,8)
            self.write = nn.MultiheadAttention(16,2,batch_first=True)
        self.route = nn.Sequential(nn.Linear(16,16),nn.GELU(),nn.Linear(16,1))
        self.verify = nn.Sequential(nn.Linear(19,24),nn.GELU(),nn.Linear(24,1))

    def organize(self,h):
        n = len(h)
        counts = torch.full((n,),4,device=h.device)
        if self.kind in ("mlp","transformer"):
            return h+self.block(h),counts
        slots = h.reshape(n,-1,4,16).mean(1)
        mask = torch.ones_like(slots[...,0],dtype=torch.bool)
        if self.kind == "perceiver":
            slots = self.read(self.latents.expand(n,-1,-1),h,h,need_weights=False)[0]
            slots = self.block(slots)
        elif self.kind == "dynamic":
            slots,mask,_,_ = self.population(slots,mask)
            counts = mask.sum(1)
        return h+self.write(h,slots,slots,key_padding_mask=~mask,need_weights=False)[0],counts

    def induce(self,x,y):
        if x.ndim!=3 or x.shape!=y.shape or x.size(2)!=4 or x.size(1)<2:
            raise ValueError("expected at least two matching four-dimensional examples")
        delta = y-x
        features = self.basis(torch.cat((x,y),2).unsqueeze(-1))
        weights,error,_ = candidates(features,delta,self.selector)
        energy = delta.square().mean(1)[:,None].expand_as(error)
        relative = error/(energy+1e-6)
        recurrent,size = self.structure.T[:,:,None].expand(-1,len(self.selector),4).unbind(0)
        info = torch.stack((relative,(relative+1e-6).log(),energy,weights.square().sum(2).log1p(),
                            recurrent.expand_as(error),size.expand_as(error)),-1)
        h,counts = self.organize(self.encode(info.flatten(1,2)))
        logits = self.route(h).view(-1,len(self.selector),4)
        gate = logits.softmax(1)
        w = self.selector.flatten(0,1).T @ (weights*gate[:,:,None]).flatten(1,2)
        errors = (self.execute(w,x)-y).abs()
        summary = h.mean(1).expand(3,-1,-1)
        stats = torch.stack((errors.mean((2,3)),errors.amax((2,3)),
                             gate.amax(1).mean(1).expand(3,-1)),-1)
        confidence = self.verify(torch.cat((summary,stats),2)).squeeze(-1).T
        return w,confidence,counts

    def step(self,w,x,state):
        values = torch.cat((x,state),2)
        return x+self.basis(values.unsqueeze(-1)).flatten(2)@w

    def execute(self,w,x):
        states = []
        current = x
        for _ in range(3):
            current = self.step(w,x,current)
            states.append(current)
        return torch.stack(states)

    def answer(self,w,x,depth):
        rows = torch.arange(len(x),device=x.device)
        state = x
        result = torch.empty_like(x)
        for t in range(1,4):
            state = self.step(w[rows],x[rows],state)
            done = depth[rows] == t
            result[rows[done]] = state[done]
            rows,state = rows[~done],state[~done]
            if not len(rows):
                break
        if len(rows):
            raise ValueError("invalid execution depth")
        return result


def select(logits,threshold):
    ready = logits.sigmoid() >= threshold
    ready[:,-1] = True
    return ready.long().argmax(1)+1


def acquire(model,x,y,initial,request,threshold):
    w,logits,count = initial
    need = logits.sigmoid().amax(1) < threshold
    idx = torch.where(need)[0]
    if not len(idx):
        return w,logits,count,need
    extra_x,extra_y = request(idx)
    if extra_x.shape != extra_y.shape or len(extra_x)!=len(idx) or not extra_x.size(1):
        raise ValueError("expected additional examples for requested rows")
    revised = model.induce(torch.cat((x[idx],extra_x),1),torch.cat((y[idx],extra_y),1))
    result = [v.clone() for v in initial]
    for v,new in zip(result,revised,strict=True):
        v[idx] = new
    return *result,need
