"""Variable-width operator induction by learned feature reweighting."""
import torch
from torch import nn

from loops.workspace import Workspace


def sample(n, width, shots, seed, topology, family="base", device="cpu", *, trace=False):
    graphs = {
        "single": [(0,1)],
        "chain": [(i,i+1) for i in range(width-1)],
        "fork": [(0,i) for i in range(1,width)],
        "join": [(0,2),(1,2),(2,3)],
        "diamond": [(0,1),(0,2),(1,3),(2,3)],
        "parallel": [(i,i+1) for i in range(0,width-1,2)],
        "fanin": [(i,width-1) for i in range(width-1)],
    }
    if width < 4 or topology not in graphs or family not in ("base","sine","cubic"):
        raise ValueError("invalid graph or family")
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape, generator=g, device=device)
    order = rand(n,width).argsort(1)
    values = 2*rand(n,32+shots,width)-1
    out = values.clone()
    rows = torch.arange(n,device=device)
    for i,j in graphs[topology]:
        v = out[rows, :, order[:,i]]
        a = (.4+.9*rand(n,1))*torch.sign(rand(n,1)-.5)
        b = .6*rand(n,1)-.3
        if family == "base":
            delta = a*v.tanh()+b*v.square()/(1+v.square())
        elif family == "sine":
            delta = a*(3*v).sin()+b*v.cos()
        else:
            delta = a*v.pow(3)/(1+v.square())+b*v
        out[rows, :, order[:,j]] += delta
    data = values[:,32:],out[:,32:],values[:,:32],out[:,:32]
    if trace:
        edges = torch.zeros(n,width,width,dtype=torch.bool,device=device)
        for i,j in graphs[topology]:
            edges[rows,order[:,i],order[:,j]] = True
        return *data,edges
    return data


class Discovery(nn.Module):
    step = Workspace.step

    def __init__(self):
        super().__init__()
        self.basis = nn.Sequential(nn.Linear(1,24),nn.GELU(),nn.Linear(24,2))
        self.route = nn.Sequential(nn.Linear(3,16),nn.GELU(),nn.Linear(16,1))
        self.cutoff = nn.Parameter(torch.tensor(-5.))

    def induce(self,x,y,*,dense=False,prune=True):
        if x.ndim != 3 or x.shape != y.shape or x.size(1)<2 or x.size(2)<2:
            raise ValueError("expected matching demonstration batches")
        features = self.basis(torch.cat((x,y),2).unsqueeze(-1))
        return self.infer(x,y,features,dense=dense,prune=prune)

    def infer(self,x,y,features,*,dense=False,prune=True):
        n,k,d = x.shape
        width = features.size(-1)
        a = features.flatten(2)
        delta = (y-x).transpose(1,2).unsqueeze(-1)
        # Exclude both copies of the destination to prevent fitting y_i - x_i directly.
        allowed = (1-torch.eye(d,device=x.device)).repeat(1,2)
        scale = allowed.expand(n,-1,-1)
        eye = torch.eye(k,device=x.device)
        energy = delta.square().mean(2)
        for i in range(4):
            at = a.transpose(1,2)[:,None]*scale.repeat_interleave(width,2).unsqueeze(-1)
            w = at @ torch.linalg.solve(a[:,None]@at+.003*eye, delta)
            if dense or i==3:
                break
            power = w.view(n,d,2*d,width).square().sum(-1)
            info = torch.stack(((power+1e-7).log(),(power/(power.sum(2,keepdim=True)+1e-7)),
                                (energy+1e-7).log().expand_as(power)),-1)
            scale = allowed*self.route(info).squeeze(-1).clamp(-12,6).exp()
        if prune:
            # One operator slot per source version and destination, with a learned threshold.
            norm = w.view(n,d,2*d,width).norm(dim=-1)
            prob = ((norm-self.cutoff.exp())*40).sigmoid()
            keep = (prob>.5).float()+(prob-prob.detach())
            w = w*keep.repeat_interleave(width,2).unsqueeze(-1)
        return w.squeeze(-1).transpose(1,2)

    def execute(self,w,q,rounds):
        state = q
        result = []
        for _ in range(rounds):
            state = self.step(w,q,state)
            result.append(state)
        return torch.stack(result)
