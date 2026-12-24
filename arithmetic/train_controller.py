import argparse
import json
from pathlib import Path
import torch

from arithmetic.controller import Controller
from arithmetic.critic import carry_cases, load
from arithmetic.experiment import measure, rate
from arithmetic.lwm import digits, examples


def train(seed, answer_only):
    torch.manual_seed(seed)
    net = Controller().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    data = examples(262144, seed + 7000).cuda()
    steps = 3500 if answer_only else 2000
    for i in range(1, steps + 1):
        batch = data[torch.randint(len(data), (512,), device="cuda")]
        loss = net.answer_loss(batch) if answer_only else net.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]["lr"] = rate(i, steps)
        opt.step()
    return net.eval()


@torch.inference_mode()
def verify_columns(net):
    pair = torch.cartesian_prod(torch.arange(10), torch.arange(10)).cuda()
    x = pair * 11111111
    h, logits = net.encode(x)
    for bit in (0, 1):
        incoming = torch.full_like(logits[..., 0], bit, dtype=torch.long)
        incoming[:, 0] = 0
        total = pair.sum(1, keepdim=True) + incoming
        action = logits.argmax(-1)
        message = torch.where(action == 2, incoming, action)
        if not torch.equal(message, total // 10):
            raise AssertionError("incorrect carry decision")
        if not torch.equal(net.read(h, incoming).argmax(-1), total % 10):
            raise AssertionError("incorrect digit")
    if not torch.equal(net(x)[0], digits(x.sum(1), 9)):
        raise AssertionError("repeated digit mismatch")


@torch.inference_mode()
def evaluate(net, old, x):
    y = digits(x.sum(1), 9)
    pred, work = net(x)
    full, _ = net(x, dense=True)
    if not torch.equal(pred, full):
        raise AssertionError("sparse and full routes disagree")
    def exact(a):
        return (a == y).all(1).float().mean().item()
    def latency(fn):
        cases = iter(x.split(1))
        return measure(lambda: fn(next(cases)))
    return dict(n=len(x), accuracy=exact(pred), dense_accuracy=exact(full),
                original_accuracy=exact(old.serial(old.encode(x)).argmax(-1)),
                extra_slots=work[:, 0].float().mean().item(),
                depth=work[:, 1].float().mean().item(),
                depth_counts=work[:, 1].bincount(minlength=8).tolist(),
                reads=work[:, 2].float().mean().item(),
                sparse_ms=latency(net), dense_ms=latency(lambda b: net(b, dense=True)),
                original_ms=latency(lambda b: old.serial(old.encode(b)).argmax(-1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    name = "answer" if args.answer_only else "controller"
    torch.cuda.set_per_process_memory_fraction(0.20)
    torch.set_float32_matmul_precision("high")
    Path("runs").mkdir(exist_ok=True)
    for seed in (17, 29, 41):
        path = f"runs/{name}-{seed}.pt"
        if not args.evaluate:
            torch.save(train(seed, args.answer_only).state_dict(), path)
        net = Controller().cuda().eval()
        net.load_state_dict(torch.load(path, weights_only=True))
        verify_columns(net)
        old = load(seed, 8, True)
        for group, x in [("random", examples(16384, 9051, True)), ("carry", carry_cases(4096, 9052))]:
            print(json.dumps(dict(seed=seed, group=group, links=net.links.argmax(1).tolist(),
                                  **evaluate(net, old, x.cuda()))), flush=True)
