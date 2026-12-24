"""Measure exact execution, edge recovery and stopping on independent graphs."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from v3.data import batch, irregular
from v3.models import Workspace
from v4.model import Routed, encode_references, solve


@torch.inference_mode()
def check(net, x, y, query, encoded):
    pred, stops, links = [], [], []
    for raw in x.split(32):
        raw = raw.cuda()
        inp = encode_references(raw) if encoded else raw
        decoded = net.decode_refs(inp) if isinstance(net, Routed) else inp
        ids = F.normalize(net.address(decoded[..., :96].reshape(*decoded.shape[:2], 3, 32)), dim=-1)
        for i in (1, 2):
            matches = ids[:, :, i] @ ids[:, :, 0].transpose(1, 2)
            truth = raw[..., i*32:(i+1)*32] @ raw[..., :32].transpose(1, 2)
            mask = raw[..., 96:].argmax(-1) >= (2 if i == 1 else 4)
            links.append((matches.argmax(-1) == truth.argmax(-1))[mask])
        answers, rounds = solve(logits for logits, _ in net.iterate(inp, x.size(1)))
        pred.append(answers.cpu())
        stops.append(rounds.cpu())
    steps = torch.cat(stops)
    ok = (torch.cat(pred) == y) & (steps[:, None] >= 0)
    return dict(n=len(x), accuracy=ok.gather(1, query[:, None]).float().mean().item(),
                entire=ok.all(1).float().mean().item(), edges=torch.cat(links).float().mean().item(),
                exhausted=(steps < 0).sum().item(), rounds=steps.clamp_min(0).sum().item()/max(1, (steps>=0).sum().item()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--offset", type=int, default=813)
    parser.add_argument("--hard", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision("high")
    paths = sorted(args.folder.glob("*.pt"))
    if not paths:
        parser.error("no checkpoints found")
    for path in paths:
        weights = torch.load(path, weights_only=True, map_location="cpu")
        encoded = "map_ref.weight" in weights or "mix" in weights
        net = Routed("mix" in weights) if encoded else Workspace(adaptive=False, anchored=True)
        if args.hard:
            if "mix" not in weights:
                parser.error("--hard requires a mixing checkpoint")
            net.hard = True
        net.load_state_dict(weights)
        net.cuda().eval()
        for d in (8, 64, 0):
            if d:
                x, trace, q = batch(1280, d, 15000000 + args.offset + d)
                y = trace[-1]
            else:
                x, y, q, _ = irregular(512, 128, 1600731 + args.offset)
            print(json.dumps(dict(seed=int(path.stem), hard=args.hard, graph=d or "irregular",
                                  **check(net, x, y, q, encoded))), flush=True)
