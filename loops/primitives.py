"""Generate reusable scalar functions from unordered demonstration pairs."""
import torch
from torch import nn

KINDS = ("generated","static","residual","hyper","transformer","perceiver")


def examples(n,shots,seed,family,device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape,generator=g,device=device)
    x = 2*rand(n,shots+32,1)-1
    a,b,c = (2*rand(3,n,1,1)-1).unbind()
    if family=="base":
        y = a*x.tanh()+.3*b*x.square()/(1+x.square())
    elif family=="wave":
        y = (.7+.3*a)*((5+3*b)*x+3*c).sin()
    elif family=="kink":
        y = a*x+b*(x-.6*c).abs()
    elif family=="chirp":
        y = (.7+.3*a)*(5*x.square()+b*x+3*c).sin()
    elif family=="bump":
        y = (.7+.3*a)*(-((x-.6*c)*(5+2*b)).square()).exp()
    elif family=="cubic":
        y = a*x.pow(3)/(1+x.square())+.3*b*x
    else:
        raise ValueError(family)
    return x[:,32:],y[:,32:],x[:,:32],y[:,:32]


def fit(features,y):
    at = features.transpose(1,2)
    eye = torch.eye(features.size(2),device=y.device)
    return torch.linalg.solve(at@features+.002*eye,at@y)


class Primitive(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        if kind in ("static","residual"):
            self.params = nn.Parameter(torch.randn(1,2,12)*.4)
        if kind=="static":
            return
        self.encode = nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,32))
        if kind in ("generated","residual","hyper"):
            self.head = nn.Sequential(nn.Linear(32,64),nn.GELU(),
                                      nn.Linear(64,36 if kind=="hyper" else 24))
            if kind=="residual":
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)
        else:
            self.block = nn.TransformerEncoderLayer(32,4,64,dropout=0.,batch_first=True)
            if kind=="perceiver":
                self.latents = nn.Parameter(torch.randn(8,32)*.2)
                self.read = nn.MultiheadAttention(32,4,batch_first=True)
            self.query = nn.Linear(1,32)
            self.decode = nn.MultiheadAttention(32,4,batch_first=True)
            self.out = nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,1))

    @staticmethod
    def features(params,x):
        return (8*x*params[:,:1]+3*params[:,1:2]).sin()

    def induce(self,x,y):
        if x.ndim!=3 or x.size(-1)!=1 or x.shape!=y.shape or x.size(1)<2:
            raise ValueError("expected matching scalar examples")
        if self.kind=="static":
            params = self.params.expand(len(x),-1,-1)
        else:
            h = self.encode(torch.cat((x,y),2))
            if self.kind=="perceiver":
                h = self.read(self.latents.expand(len(x),-1,-1),h,h,need_weights=False)[0]
            if self.kind in ("transformer","perceiver"):
                return self.block(h)
            params = self.head(h.mean(1)).reshape(len(x),-1,12)
            if self.kind=="residual":
                params = self.params + .1*params
            if self.kind=="hyper":
                return params
        weights = fit(self.features(params,x),y)
        return torch.cat((params,weights.transpose(1,2)),1)

    def apply_slot(self,z,q):
        if self.kind in ("transformer","perceiver"):
            return self.out(self.decode(self.query(q),z,z,need_weights=False)[0])
        return self.features(z,q)@z[:,2:].transpose(1,2)


def compact(base,x,y,q):
    return base(q)@fit(base(x),y)


def adapt(m,base,x,y,q):
    if x.size(1)<4 or x.shape!=y.shape:
        raise ValueError("need four or more demonstration pairs")
    k = x.size(1)//4
    check = compact(base,x[:,:-k],y[:,:-k],x[:,-k:])
    need = (check-y[:,-k:]).abs().amax((1,2))>.1
    pred = compact(base,x,y,q)
    if need.any():
        pred[need] = m.apply_slot(m.induce(x[need],y[need]),q[need])
    return pred,need
