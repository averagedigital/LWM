"""Fit and test scalar operator generators with a frozen compact reference."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from loops.discovery import Discovery
from loops.operator_bench import score
from loops.primitives import KINDS, Primitive, adapt, compact, examples, fit
from loops.reasoning import SEEDS


def train(m,seed,steps=1600):
    device = next(m.parameters()).device
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for i in range(steps):
        family = ("base","wave","kink")[i%3]
        x,y,q,t = examples(96,(8,24)[i//3%2],seed*10000+i,family,device)
        loss = (m.apply_slot(m.induce(x,y),q)-t).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")


@torch.no_grad()
def evaluate(m,base,data):
    x,y,q,t = data
    z = m.induce(x,y)
    pred = m.apply_slot(z,q)
    stats = dict(full=score(pred,t),swapped=score(m.apply_slot(z.roll(1,0),q),t),
                 floats=z[0].numel())
    if m.kind in ("generated","static","residual"):
        small = compact(base,x,y,q)
        adaptive,need = adapt(m,base,x,y,q)
        bad = (small-t).abs().amax((1,2))>.1
        # Keep target examples and refit only the readout on another task's features.
        other = z.roll(1,0)[:,:2]
        refit = m.features(other,q)@fit(m.features(other,x),y)
        stats.update(compact=score(small,t),adaptive=score(adaptive,t),refit=score(refit,t),
                     expanded=float(need.float().mean()),bad=float(bad.float().mean()),
                     missed=float((bad&~need).float().mean()),
                     false_positive=float((~bad&need).float().mean()))
    return stats


def run(weights,output):
    output.mkdir(parents=True)
    for seed in SEEDS:
        base = Discovery().cuda().eval().requires_grad_(False)
        base.load_state_dict(torch.load(weights/f"{seed}-learned.pt",weights_only=True))
        for kind in KINDS:
            torch.manual_seed(seed)
            m = Primitive(kind).cuda()
            start = perf_counter()
            train(m,seed)
            stats = dict(seconds=perf_counter()-start,params=sum(p.numel() for p in m.parameters()))
            m.eval().requires_grad_(False)
            for family in ("base","wave","kink","chirp","bump","cubic"):
                for k in (8,24):
                    batch = examples(1024,k,8100+k,family,"cuda")
                    stats[f"{family}-{k}"] = evaluate(m,base.basis,batch)
            tag = f"{seed}-{kind}"
            torch.save(m.state_dict(),output/f"{tag}.pt")
            (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
            print(tag,stats["seconds"],stats["chirp-24"]["full"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    run(**vars(parser.parse_args()))
