"""Joint training and paired early-readout evaluation on Oxford-IIIT Pet."""
import argparse
import json
from pathlib import Path

import torch

from vision.segmentation.model import Pets


def splits(root):
    seen = set()
    parts = []
    for split in ("trainval", "test"):
        rows = []
        for line in (root / "annotations" / (split+".txt")).read_text().splitlines():
            name, breed, species, _ = line.split()
            if name in seen:
                raise ValueError("duplicate image")
            if not name.replace("_", "").isalnum() or not (1 <= int(breed) <= 37 and species in ("1", "2")):
                raise ValueError("invalid pet annotation")
            seen.add(name)
            rows.append((name, int(species)-1, int(breed)-1))
        parts.append(rows)
    if list(map(len, parts)) != [3680, 3669]:
        raise ValueError("incomplete Oxford-IIIT Pet split")
    return parts


def load(root, rows):
    from PIL import Image
    images, masks = [], []
    for name, _, _ in rows:
        with Image.open(root / "images" / (name+".jpg")) as image:
            rgb = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            images.append(torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8))
        with Image.open(root / "annotations" / "trimaps" / (name+".png")) as mask:
            data = mask.resize((64, 64), Image.Resampling.NEAREST).tobytes()
            masks.append(torch.frombuffer(bytearray(data), dtype=torch.uint8))
    x = torch.stack(images).reshape(-1, 64, 64, 3).permute(0, 3, 1, 2).float()/255
    trimap = torch.stack(masks).reshape(len(rows), 64, 64)
    if trimap.min() < 1 or trimap.max() > 3:
        raise ValueError("invalid trimap")
    _, species, breeds = zip(*rows)
    return [t.cuda() for t in (x, torch.tensor(species), torch.tensor(breeds), 2-trimap.long())]


def scores(out, targets):
    acc = [(a.argmax(1) == b).float().mean().item() for a, b in zip(out[:2], targets[:2])]
    pred = (out[2] > 0) & (targets[2] >= 0)
    truth = targets[2] == 1
    return acc + [float((pred & truth).sum() / (pred | truth).sum())]


def fit(x, y, fixed, objective):
    model = Pets(fixed=fixed).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    for epoch in range(6):
        for ids in torch.randperm(len(x), device=x.device).split(128):
            opt.zero_grad()
            loss = objective(model, x[ids], [t[ids] for t in y], 8)
            loss.backward()
            opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        print(json.dumps(dict(epoch=epoch+1, loss=loss.item())), flush=True)
    return model


def run(root, output, seed, *, free=False, fixed=False):
    torch.manual_seed(seed)
    train, test = splits(root)
    x, *y = load(root, train)
    price = 0. if free else .002
    model = fit(x, y, fixed, lambda m, batch, targets, n: m.loss(batch, targets, n, price))
    with output.open("xb") as file:
        torch.save(model.state_dict(), file)
    model.eval()
    x, *y = load(root, test)
    for budget in (1, 8):
        out, stats = zip(*(model.predict(batch, budget) for batch in x.split(128)))
        values = scores([torch.cat(parts) for parts in zip(*out)], y)
        counts = {k: torch.cat([s[k] for s in stats]) for k in stats[0]}
        means = {k: v.float().mean(0).tolist() for k, v in counts.items()}
        mixed = (counts["steps"] != counts["steps"][:, :1]).any(1)
        print(json.dumps(dict(seed=seed, free=free, fixed=fixed, budget=budget, scores=values, mixed=int(mixed.sum()), **means)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    run(args.root, args.output, args.seed, free=args.free, fixed=args.fixed)
