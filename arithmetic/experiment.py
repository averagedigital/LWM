import json
import time
import math
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from arithmetic.lwm import Workspace, digits, examples


@torch.inference_mode()
def measure(fn):
    for _ in range(10):
        fn()
    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            fn()
        torch.cuda.synchronize()
        samples.append(1000*(time.perf_counter()-t)/50)
    return sorted(samples)[2]


@torch.inference_mode()
def evaluate(model, x, y):
    z = model.encode(x)
    p = model.parallel(z)
    ar = model.serial(z)
    def exact(logits):
        return (logits.argmax(-1) == y).all(1).float().mean().item()
    return dict(parallel=exact(p), serial=exact(ar), shuffled=exact(model.parallel(z.roll(1,0))),
                digit=(p.argmax(-1)==y).float().mean().item(),
                parallel_ms=measure(lambda: model.parallel(z[:1])),
                serial_ms=measure(lambda: model.serial(z[:1])),
                total_ms=measure(lambda: model.parallel(model.encode(x[:1]))))


def rate(i, steps):
    return 0.003 * (0.55 + 0.45 * math.cos(math.pi * (i-1)/(steps-1)))


def run(seed, slots, interact, paired, decay, steps=3500):
    torch.manual_seed(seed)
    model = Workspace(slots, interact, paired).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
    train = examples(524288, seed).cuda()
    test = examples(8192, 99, True).cuda()
    y = digits(test.sum(1), 9)
    target = digits(train.sum(1), 9)
    name = f"{int(paired)}-{seed}-{slots}-{int(interact)}"
    if decay:
        name = "decay-" + name
    torch.cuda.reset_peak_memory_stats()
    for i in range(1,steps+1):
        ids = torch.randint(len(train), (512,), device="cuda")
        labels = target[ids]
        z = model.encode(train[ids])
        prev = F.pad(labels[:, :-1], (1,0), value=10)
        loss = sum(F.cross_entropy(model.parallel(z, t).transpose(1,2), labels)
                   for t in (None, prev)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if decay:
            opt.param_groups[0]["lr"] = rate(i, steps)
        opt.step()
        if i % 500 == 0:
            print(name, i, loss.item(), flush=True)
        if i in (1000, steps):
            torch.save(model.state_dict(), f"runs/{name}-{i}.pt")
    row = dict(name=name, params=sum(t.numel() for t in model.parameters()),
               **evaluate(model, test, y), peak_mb=torch.cuda.max_memory_allocated()/1e6)
    print(json.dumps(row), flush=True)
    with open("runs/results.jsonl","a") as out:
        print(json.dumps(row),file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--decay", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.20)
    torch.set_float32_matmul_precision("high")
    Path("runs").mkdir(exist_ok=True)
    for seed in (17, 29, 41):
        for config in [(8, True), (8, False), (1, False)]:
            run(seed, *config, paired=args.paired, decay=args.decay)
