"""Validation-selected fixed exits, adaptive policies and synchronized latency."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from vision.segmentation.decisions import Scores, route
from vision.segmentation.distill import partition
from vision.segmentation.model import Pets
from vision.segmentation.refinement import states
from vision.segmentation.train import load, scores, splits


def best_depth(metrics):
    return [1+max(range(len(col)), key=col.__getitem__) for col in zip(*metrics)]


@torch.inference_mode()
def fixed(model, x, depths):
    if model.training or len(depths) != 3 or min(depths) < 1:
        raise ValueError("eval model and three positive depths required")
    outputs = [None]*3
    for t, (pixels, ctx) in enumerate(states(model, x, max(depths)), 1):
        for i, depth in enumerate(depths):
            if t == depth:
                outputs[i] = model.decode(i, ctx[:, i], pixels)
    return outputs


@torch.inference_mode()
def validate(model, x, *y):
    traces = [list(states(model, batch, 8)) for batch in x.split(128)]
    metrics = []
    for step in zip(*traces):
        outputs = [torch.cat([model.decode(i, ctx[:, i], pixels) for pixels, ctx in step])
                   for i in range(3)]
        metrics.append(scores(outputs, y))
    return best_depth(metrics)


def latency(fn, x, size):
    times = []
    for i in range(110):
        start = i*size % (len(x)-size+1)
        batch = x[start:start+size]
        torch.cuda.synchronize()
        begin = time.perf_counter()
        fn(batch)
        torch.cuda.synchronize()
        if i >= 10:
            times.append((time.perf_counter()-begin)*1000)
    return [statistics.median(times), sorted(times)[94]]


@torch.inference_mode()
def evaluate(seed, saved, validation, test):
    base, control, student = Pets(), Pets(), Pets()
    value, selector = Scores(), Scores()
    for name, net in (("base", base), ("control", control), ("student", student),
                      ("value", value), ("selector", selector)):
        net.load_state_dict(saved[name])
        net.cuda().eval()
    depths = validate(base, *validation)
    x, *labels = test
    for name, model, exits in (("first", base, [1]*3), ("last", base, [8]*3),
                               ("fixed", base, depths), ("control", control, [1]*3),
                               ("student", student, [1]*3)):
        def infer(batch):
            return fixed(model, batch, exits)
        out = [torch.cat(z) for z in zip(*(infer(b) for b in x.split(128)))]
        report(seed, name, infer, x, scores(out, labels), exits, max(exits))
    for name, heads in (("value", dict(value=value)), ("selector", dict(selector=selector)),
                        ("combined", dict(value=value, selector=selector))):
        def infer(batch):
            return route(base, batch, 8, **heads)
        preds, choices, stops = zip(*(infer(b) for b in x.split(128)))
        out = [torch.cat(z) for z in zip(*preds)]
        work = torch.cat(stops).amax(1).float().mean().item()
        report(seed, name, infer, x, scores(out, labels), torch.cat(choices).float().mean(0).tolist(), work)


def report(seed, mode, infer, x, metrics, chosen, work):
    print(json.dumps(dict(seed=seed, mode=mode, scores=metrics, chosen=chosen, work=work,
                          ms1=latency(infer, x, 1), ms128=latency(infer, x, 128))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    trainval, test = splits(args.root)
    _, val = partition(trainval)
    random.Random(113).shuffle(test)
    validation, data = load(args.root, val), load(args.root, test)
    for seed in (17, 29, 41):
        saved = torch.load(args.folder / f"paired{seed}.pt", map_location="cpu", weights_only=True)
        if saved["validation"] != [r[0] for r in val]:
            raise ValueError("validation split mismatch")
        evaluate(seed, saved, validation, data)
