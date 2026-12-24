"""Measure compute allocation across equal-size graphs without a depth hint."""
import argparse
from pathlib import Path

import torch

from loops.controller import teach
from loops.evaluate import score
from loops.models import build
from v3.data import batch, irregular


def compare(net, x, y, q):
    x = x.cuda()
    for verify in (False, True):
        out, masks, _ = net.execute(x, x.size(1)+2, verify=verify)
        pred = out.argmax(-1).masked_fill(~out.isfinite().any(-1), -1)
        widths = torch.stack(masks).sum(-1)
        steps = (widths > 0).sum(0)
        peaks = widths.max(0).values
        print(dict(verify=verify, n=len(x), nodes=x.size(1), correct=score(pred.cpu(), y, q),
                   rounds=(int(steps.min()), int(steps.max())), width=(int(peaks.min()), int(peaks.max())),
                   incomplete=int((pred < 0).any(1).sum())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.22)
    model = build("controller")
    model.executor.load_state_dict(torch.load(args.folder / "dynamic.pt", map_location="cpu", weights_only=True))
    teach(model)
    model.cuda().eval()
    x, trace, q = batch(320, 64, 31000064)
    compare(model, x, trace[-1], q)
    x, y, q, _ = irregular(256, 128, 51000000)
    compare(model, x, y, q)
