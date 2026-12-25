"""Variable-basis Discovery and reuse of fitted scalar operations."""
import torch
from torch import nn

from loops.discovery import Discovery


def operators(n,seed,device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    return 2*torch.rand(3,n,3,generator=g,device=device)-1


def transform(x,rule):
    a,b,c = rule.unbind(-1)
    return torch.stack((a*x.tanh()+.3*b*x.square()/(1+x.square()),
                        (.7+.3*a)*((5+3*b)*x+3*c).sin(),
                        .5*(a*x+b*(x-.6*c).abs())),0)


def tasks(rules,n,shots,seed,kind):
    device = rules.device
    g = torch.Generator(device=device).manual_seed(seed)
    x = 2*torch.rand(n,shots+32,4,generator=g,device=device)-1
    order = torch.rand(n,4,generator=g,device=device).argsort(1)
    ids = torch.randint(rules.size(1),(n,3),generator=g,device=device)
    start = torch.randint(3,(n,),generator=g,device=device)
    stride = {"seen":1,"held":-1,"fork":-1}[kind]
    y = x.clone()
    rows = torch.arange(n,device=device)
    for i in range(3):
        src = order[:,0 if kind=="fork" else i]
        family = (start+stride*i)%3
        v = y[rows,:,src]
        delta = transform(v,rules[family,ids[:,i],None])[family,rows]
        y[rows,:,order[:,i+1]] += delta
    return x[:,32:],y[:,32:],x[:,:32],y[:,:32]


class Waves(nn.Module):
    def __init__(self):
        super().__init__()
        self.params = nn.Parameter(torch.randn(2,12)*.4)

    def forward(self,x):
        return (8*x*self.params[0]+3*self.params[1]).sin()


class Library(Discovery):
    def __init__(self,kind):
        super().__init__()
        if kind not in ("compact","shared","expand"):
            raise ValueError(kind)
        self.kind = kind
        if kind!="compact":
            self.basis = Waves()
        if kind=="expand":
            self.generate = nn.Sequential(nn.Linear(4,24),nn.GELU(),nn.Linear(24,3))

    def features(self,v,extra):
        f = self.basis(v.unsqueeze(-1))
        if extra is None:
            return f
        freq,bias,gate = extra.unbind(1)
        extra_value = (v*freq[:,None,None]*8+bias[:,None,None]*3).sin()*gate[:,None,None]
        return torch.cat((f,extra_value.unsqueeze(-1)),-1)

    def create(self,x,y):
        if self.kind!="expand":
            return self.induce(x,y),None
        if x.size(1)<4 or x.shape!=y.shape:
            raise ValueError("need four or more demonstration pairs")
        k = x.size(1)//4
        with torch.no_grad():
            small = self.induce(x[:,:-k],y[:,:-k])
            err = (self.execute(small,x[:,-k:],x.size(2)-1)[-1]-y[:,-k:]).abs()
            delta = (x-y).abs()
            stats = torch.stack((err.mean((1,2)),err.amax((1,2)),
                                 delta.mean((1,2)),delta.amax((1,2))),1)
        freq,bias,logit = self.generate(stats).unbind(1)
        prob = logit.sigmoid()
        gate = prob if self.training else (prob>.5).float()
        extra = torch.stack((freq,bias,gate),1)
        return self.infer(x,y,self.features(torch.cat((x,y),2),extra)),extra

    def apply_program(self,z,q):
        w,extra = z
        current = q
        rounds = []
        for _ in range(q.size(2)-1):
            current = q+self.features(torch.cat((q,current),2),extra).flatten(2)@w
            rounds.append(current)
        return torch.stack(rounds)


def remember(m,rules,seed,shots=96):
    g = torch.Generator(device=rules.device).manual_seed(seed)
    x = 4*torch.rand(3,rules.size(1),shots,generator=g,device=rules.device)-2
    y = torch.stack([transform(v,r[:,None])[i] for i,(v,r) in enumerate(zip(x,rules))])
    from loops.primitives import fit
    return fit(m.basis(x.flatten(0,1).unsqueeze(-1)),y.flatten(0,1).unsqueeze(-1)).squeeze(-1)


def recall(m,bank,x,y):
    # One possible parent per destination. Include a zero operation for roots.
    n,_,d = x.shape
    bank = torch.cat((bank,torch.zeros_like(bank[:1])))
    pred = m.basis(torch.cat((x,y),2).unsqueeze(-1))@bank.T
    a = pred.flatten(2)
    delta = y-x
    err = a.square().sum(1)[:,:,None]-2*a.transpose(1,2)@delta
    err = err.view(n,2*d,len(bank),d)
    diag = torch.eye(d,device=x.device,dtype=torch.bool).repeat(2,1)
    idx = err.masked_fill(diag[None,:,None,:],torch.inf).flatten(1,2).argmin(1)
    src = nn.functional.one_hot(idx//len(bank),2*d).to(x.dtype)
    return (src[:,:,:,None]*bank[idx%len(bank)][:,:,None]).flatten(2).transpose(1,2)
