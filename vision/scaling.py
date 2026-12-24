"""Fixed training budget CIFAR-100 width and recurrence comparisons."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core.workspace import LatentWorkspace
from vision.evaluate import latency


WIDTHS = (68, 156, 312, 496)


def parse(raw, count):
    if count <= 0 or len(raw) != count*3074:
        raise ValueError("invalid CIFAR-100 binary length")
    rows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(count, 3074)
    if rows[:, 0].max() >= 20 or rows[:, 1].max() >= 100:
        raise ValueError("invalid coarse or fine label")
    return rows[:, 2:].reshape(count, 3, 32, 32), rows[:, 1].long()


def dataset(root, name, count):
    x, y = parse((root / (name+".bin")).read_bytes(), count)
    if not (y.bincount(minlength=100) == count//100).all():
        raise ValueError("unexpected label distribution")
    return x.cuda().float()/127.5-1, y.cuda()


class ScaleModel(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width//4, 3, 2, 1), nn.BatchNorm2d(width//4), nn.GELU(),
            nn.Conv2d(width//4, width//2, 3, 2, 1), nn.BatchNorm2d(width//2), nn.GELU(),
            nn.Conv2d(width//2, width, 3, 2, 1), nn.BatchNorm2d(width), nn.GELU())
        self.head = nn.Linear(width, 100)
        self.depth = {"transformer": 0, "one": 1, "four": 4}[kind]
        if self.depth:
            self.block = LatentWorkspace(width, 16)
        else:
            self.block = nn.TransformerEncoderLayer(width, 4, 5*width, dropout=0., batch_first=True)

    def forward(self, x):
        tokens = self.encoder(x).flatten(2).transpose(1, 2)
        h = self.block(tokens, self.depth) if self.depth else self.block(tokens)
        return self.head(h.mean(1))


def run(kind, width, seed, train, test, folder):
    torch.manual_seed(seed)
    m = ScaleModel(kind, width).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=.001, fused=True)
    x, y = train
    rng = torch.Generator(device=x.device).manual_seed(seed)
    losses = []
    for epoch in range(12):
        opt.param_groups[0]["lr"] = .001*(.55+.45*math.cos(math.pi*epoch/11))
        total = x.new_zeros(())
        for ids in torch.randperm(len(x), device=x.device, generator=rng).split(512):
            batch = x[ids]
            flip = torch.rand(len(ids), 1, 1, 1, device=x.device, generator=rng) < .5
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(torch.where(flip, batch.flip(3), batch))
                error = F.cross_entropy(logits, y[ids])
            error.backward()
            opt.step()
            total += error.detach()*len(ids)
        if not torch.isfinite(total):
            raise RuntimeError("nonfinite training loss")
        losses.append(float(total/len(x)))
    m.eval()
    with torch.inference_mode():
        pred = torch.cat([m(b) for b in test[0].split(512)])
        if not torch.isfinite(pred).all():
            raise RuntimeError("nonfinite test logits")
        correct = int((pred.argmax(1) == test[1]).sum())
    with (folder / f"{kind}-{width}-{seed}.pt").open("xb") as file:
        torch.save(m.state_dict(), file)
    print(json.dumps(dict(kind=kind, width=width, seed=seed, losses=losses,
                          params=sum(p.numel() for p in m.parameters()), correct=correct)), flush=True)


def restore(folder, kind, width, seed):
    m = ScaleModel(kind, width)
    path = folder / f"{kind}-{width}-{seed}.pt"
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return m.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.35)
    if not args.measure:
        args.folder.mkdir(exist_ok=False)
        train = dataset(args.root, "train", 50000)
    test = dataset(args.root, "test", 10000)
    for seed in (17, 29, 41):
        for width in WIDTHS:
            for kind in ("transformer", "one", "four"):
                if args.measure:
                    net = restore(args.folder, kind, width, seed).cuda()
                    batch = test[0][:256]
                    timing = latency(lambda: net(batch))
                    print(json.dumps(dict(kind=kind, width=width, seed=seed, **timing)), flush=True)
                else:
                    run(kind, width, seed, train, test, args.folder)
