"""Learn adjacent operator boundaries before seeing the argument."""
import torch
from torch import nn
from torch.nn import functional as F


def generate(n, depth, seed, held, novel):
    if depth < 2:
        raise ValueError("at least two actions required")
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(6, (n, depth), generator=g)
    ids[:,1:][(ids[:,:-1] == 0) & (ids[:,1:] == 1)] = 2
    if held:
        pos = torch.randint(depth-1, (n,), generator=g)
        ids[torch.arange(n),pos] = 0
        ids[torch.arange(n),pos+1] = 1
    # Reverse the directed path while keeping the same abstract dependencies.
    src = ids%3
    edge = (3-src)*4+2-src if novel else src*4+src+1
    return (F.one_hot(edge,16)*(1-2*(ids//3))[...,None]).float().view(n,depth,4,4)


def pair(a, b):
    return torch.stack((a,b),1).flatten(2)


def analytical(p):
    # For x + f(x)B, f bounded by one and 1-Lipschitz.
    a,b = p.unflatten(-1,(4,4)).unbind(1)
    return (a.abs().sum(1,keepdim=True) @ b.abs()).amax((1,2)) > 1e-4


def teacher(ops):
    current = ops[:,0]
    pairs, labels = [], []
    for incoming in ops[:,1:].unbind(1):
        p = pair(current, incoming)
        cut = analytical(p)
        pairs.append(p)
        labels.append(cut)
        current = torch.where(cut[:,None,None],incoming,current+incoming)
    return torch.stack(pairs,1),torch.stack(labels,1)


class Controller(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(32,17),nn.GELU(),nn.Linear(17,57),
                                     nn.GELU(),nn.Linear(57,1))
        elif kind == "gru":
            self.net = nn.GRU(16,10,batch_first=True)
            self.head = nn.Linear(10,1)
        elif kind == "transformer":
            self.embed = nn.Linear(16,10)
            self.position = nn.Parameter(torch.randn(2,10)*.1)
            self.net = nn.TransformerEncoderLayer(10,2,9,dropout=0.,batch_first=True)
            self.head = nn.Linear(10,1)
        elif kind in ("shared","smooth"):
            self.net = nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,1))
        else:
            raise ValueError(kind)

    def local(self, p):
        a,b = p.abs().unflatten(-1,(4,4)).unbind(1)
        return torch.stack((a.sum(1),b.sum(2)),2)

    def forward(self, p):
        if self.kind in ("shared","smooth"):
            # Share the classifier over coordinates, without supplying a cut label.
            z = self.net(self.local(p)).squeeze(-1)
            return z.logsumexp(1) if self.kind == "smooth" else z.amax(1)
        if self.kind == "mlp":
            return self.net(p.flatten(1)).squeeze(-1)
        if self.kind == "gru":
            h = self.net(p)[1][0]
        else:
            h = self.net(self.embed(p)+self.position)[:,1]
        return self.head(h).squeeze(-1)


def stream(ops, policy, budget=None, sample=False):
    n,depth = ops.shape[:2]
    if budget is not None and not 1 <= budget <= depth:
        raise ValueError("invalid slot budget")
    storage = ops.new_zeros(n,depth if budget is None else budget,4,4)
    index = torch.zeros(n,device=ops.device,dtype=torch.long)
    rows = torch.arange(n,device=ops.device)
    current = ops[:,0]
    logp = ops.new_zeros(n)
    for t,b in enumerate(ops[:,1:].unbind(1),1):
        logits = policy(pair(current,b))
        cut = torch.rand_like(logits)<logits.sigmoid() if sample else logits>0
        free = torch.ones_like(cut)
        if budget is not None:
            need = budget-1-index
            free = (need > 0) & (need < depth-t)
            cut = torch.where(free,cut,need == depth-t)
        if sample:
            logp = logp - F.binary_cross_entropy_with_logits(logits,cut.float(),reduction="none")*free
        storage[rows,index] = current
        index = index + cut.long()
        current = torch.where(cut[:,None,None],b,current+b)
    storage[rows,index] = current
    return storage,index+1,logp


def run_slots(slots, lengths, x, activation):
    f = {"tanh": torch.tanh, "sin": torch.sin}[activation]
    for i,slot in enumerate(slots.unbind(1)):
        x = torch.where((lengths>i)[:,None,None], x+f(x)@slot, x)
    return x
