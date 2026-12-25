"""Generate reusable operators from unordered demonstration pairs."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.reasoning import SEEDS


def transform(rule, x, family="quadratic"):
    src, dst, a, b = rule.unbind(1)
    v = x.gather(2, src.long()[:,None,None].expand(-1,x.size(1),1))
    extra = {"quadratic":torch.square, "sine":torch.sin, "oscillatory":lambda u: (5*u).sin()}[family](v)
    delta = a[:,None,None]*v + b[:,None,None]*extra
    return x + delta*F.one_hot(dst.long(),4)[:,None]


def episode(n, shots, seed, held, device="cpu", family="quadratic"):
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape, generator=g, device=device)
    src = (4*rand(n)).floor()
    dst = (src + (3 if held else 1+(2*rand(n)).floor()))%4
    a = .91+.18*rand(n) if held else .5+.39*rand(n)+.61*(rand(n)>.5)
    rule = torch.stack((src,dst,a*torch.sign(rand(n)-.5),rand(n)-.5),1)
    q = 2*rand(n,32,4)-1
    x = 2*rand(n,shots,4)-1
    return x, transform(rule,x,family), q, transform(rule,q,family), rule


class Generator(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "pooled":
            self.encoder = nn.Sequential(nn.Linear(8,128),nn.GELU(),nn.Linear(128,72))
            self.decoder = nn.Sequential(nn.Linear(148,128),nn.GELU(),nn.Linear(128,4))
        elif kind == "edges":
            self.encoder = nn.Sequential(nn.Linear(2,48),nn.GELU(),nn.Linear(48,48),nn.GELU())
            self.read = nn.Sequential(nn.Linear(96,96),nn.GELU(),nn.Linear(96,9))
            self.decoder = nn.Sequential(nn.Linear(1,32),nn.GELU(),nn.Linear(32,8))
        else:
            raise ValueError(kind)

    def induce(self, x, y):
        if x.shape != y.shape or x.ndim != 3 or x.size(-1) != 4 or not x.size(1):
            raise ValueError("expected matching nonempty batches of four-dimensional examples")
        delta = y-x
        if self.kind == "pooled":
            h = self.encoder(torch.cat((x,delta),-1))
        else:
            pairs = torch.stack(torch.broadcast_tensors(x.unsqueeze(-1),delta.unsqueeze(-2)), -1)
            h = self.encoder(pairs)
        code = torch.cat((h.mean(1),h.amax(1)),-1)
        if self.kind == "pooled":
            return code
        return self.read(code)

    def apply_slot(self, z, q):
        if self.kind == "pooled":
            return q + self.decoder(torch.cat((z[:,None].expand(-1,q.size(1),-1),q),-1))
        return self.execute(self.coefficients(z),q)

    def coefficients(self, z):
        gate = z[...,0].flatten(1).softmax(1).reshape(-1,4,4,1)
        return (gate*z[...,1:]).transpose(2,3).flatten(1,2)

    def execute(self, weights, q):
        return q + self.decoder(q.unsqueeze(-1)).flatten(2) @ weights


def train(output):
    output.mkdir(parents=True)
    for seed in SEEDS:
        for kind in ("edges","pooled"):
            torch.manual_seed(seed)
            m = Generator(kind).cuda()
            opt = torch.optim.AdamW(m.parameters(),lr=.003)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,4000)
            for i in range(4000):
                x,y,q,t,_ = episode(128,(4,8,16)[i%3],seed*10000+i,False,"cuda")
                g = torch.Generator(device="cuda").manual_seed(seed*10000+i+5000)
                noise = torch.randn(y.shape,device="cuda",generator=g)*.01
                slot = m.induce(x,y+noise)
                loss = F.mse_loss(m.apply_slot(slot,q),t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
                schedule.step()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite generator loss")
            torch.save(m.state_dict(),output/f"{seed}-{kind}.pt")
            print(seed, kind, float(loss.detach()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    torch.set_num_threads(2)
    train(parser.parse_args().output)
