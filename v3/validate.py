"""Re-evaluate saved models on fresh keys and an unseen graph topology."""
import argparse
import json
from pathlib import Path

import torch

from v3.benchmark import evaluate, matmul_flops
from v3.data import irregular
from v3.models import Baseline, Workspace


@torch.inference_mode()
def topology(net, offset):
    x, y, query, levels = (a.cuda() for a in irregular(512, 128, 1600731 + offset))
    outputs, rounds = [], []
    for part in x.split(32):
        logits, work = net(part, 127)
        outputs.append(logits[-1].argmax(-1))
        rounds.append(work.max(1).values)
    ok = torch.cat(outputs) == y
    used = torch.cat(rounds)
    return dict(query_accuracy=ok.gather(1, query[:, None]).float().mean().item(),
                entire_graph=ok.all(1).float().mean().item(),
                query_depth=[int(levels.min()), int(levels.max())],
                graph_rounds=[int(used.min()), float(used.mean()), int(used.max())])


def validate(path, offset):
    kind, seed = path.stem.split("-")
    workspace = kind in ("workspace", "anchored")
    net = Workspace(anchored=kind == "anchored") if workspace else Baseline(kind)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net.cuda().eval()
    variants = ["fixed", "compact", "identity"] if workspace else [kind]
    for variant in variants:
        if workspace:
            net.adaptive = variant != "fixed"
            net.compact = variant != "fixed"
            if variant == "identity":
                net.address = torch.nn.Identity()
        label = f"{kind}-{variant}" if workspace else kind
        row = dict(model=label, seed=int(seed))
        if variant != "identity":
            short = evaluate(net, 8, 15000000 + offset)
            row.update(accuracy8=short["accuracy"], ms8=short["ms"],
                       flops8=matmul_flops(label, 8, short.get("updates")))
        long = evaluate(net, 64, 15000000 + offset)
        row.update(accuracy64=long["accuracy"], tasks64=long["tasks"])
        if workspace and net.adaptive:
            row.update(topology(net, offset))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision("high")
    for folder in args.folders:
        for checkpoint in sorted(folder.glob("*.pt")):
            validate(checkpoint, args.offset)
