import json
import torch
from arithmetic.critic import carry_cases, load
from arithmetic.experiment import measure
from arithmetic.lwm import digits, examples


def uncertain(logits):
    return (logits.softmax(-1).amax(-1) < 0.99).any(1)


@torch.inference_mode()
def evaluate(model, x):
    y = digits(x.sum(1), 9)
    z = model.encode(x)
    fast = model.parallel(z)
    slow = model.serial(z)
    route = uncertain(fast)
    chosen = torch.where(route[:, None, None], slow, fast)

    def decode(batch):
        state = model.encode(batch)
        logits = model.parallel(state)
        return model.serial(state) if uncertain(logits).item() else logits

    def accuracy(logits):
        return (logits.argmax(-1) == y).all(1).float().mean().item()

    i = iter(range(len(x)))
    def next_case():
        j = next(i)
        return decode(x[j:j+1])

    return dict(parallel=accuracy(fast), serial=accuracy(slow), adaptive=accuracy(chosen),
                fraction_serial=route.float().mean().item(), adaptive_ms=measure(next_case),
                serial_ms=measure(lambda: model.serial(model.encode(x[:1]))),
                parallel_ms=measure(lambda: model.parallel(model.encode(x[:1]))))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.20)
    torch.set_float32_matmul_precision("high")
    for seed in (17, 29, 41):
        net = load(seed, 8, True)
        for group, data in [("random", examples(16384, 735, True)), ("carry", carry_cases(4096, 813))]:
            print(json.dumps(dict(seed=seed, group=group, **evaluate(net, data.cuda()))))
