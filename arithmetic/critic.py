import json
import torch
from arithmetic.experiment import measure
from arithmetic.lwm import Workspace, digits, examples


def load(seed, slots, interact):
    net = Workspace(slots, interact, paired=True)
    path = f"runs/decay-1-{seed}-{slots}-{int(interact)}-3500.pt"
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().cuda()


def carry_cases(n, seed):
    rng = torch.Generator().manual_seed(seed)
    a, b = torch.randint(10**8, (2, 4*n), generator=rng)
    b = b // 10**7 * 10**7 + (-a) % 10**7
    held = (torch.minimum(a,b)*10**8 + torch.maximum(a,b)) % 101 < 50
    x = torch.stack((a,b),1)[held & (a % 10 != 0)][:n]
    if len(x) != n:
        raise ValueError("Insufficient carry cases")
    return x


@torch.inference_mode()
def evaluate(seed):
    x = examples(16384, 537, test=True).cuda()
    y = digits(x.sum(1), 9)
    generator = load(seed, 1, False)
    z = generator.encode(x)
    baseline = generator.serial(z).argmax(-1)
    ok = (baseline == y).all(1)
    hard = carry_cases(4096, 812).cuda()
    target = digits(hard.sum(1), 9)
    for interact in (True, False):
        critic = load(seed, 8, interact)
        def predict(batch):
            return critic.parallel(critic.encode(batch))
        votes = predict(x)
        guided = generator.serial(z, votes).argmax(-1)
        good = (guided == y).all(1)
        direct = (votes.argmax(-1) == y).all(1)
        state = critic.encode(hard)
        def hard_exact(logits):
            return (logits.argmax(-1) == target).all(1).float().mean().item()
        print(json.dumps(dict(seed=seed, interact=interact, n=len(x),
              carry_parallel=hard_exact(critic.parallel(state)),
              carry_serial=hard_exact(critic.serial(state)),
              serial_ms=measure(lambda: critic.serial(critic.encode(x[:1]))),
              baseline=ok.sum().item(), direct=direct.sum().item(), guided=good.sum().item(),
              fixed=(good & ~ok).sum().item(), damaged=(ok & ~good).sum().item(),
              first_fixed=((baseline[:,0]!=y[:,0]) & good).sum().item(),
              baseline_ms=measure(lambda: generator.serial(generator.encode(x[:1]))),
              direct_ms=measure(lambda: predict(x[:1])),
              guided_ms=measure(lambda: generator.serial(generator.encode(x[:1]), predict(x[:1]))))),
              flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.20)
    torch.set_float32_matmul_precision("high")
    for seed in (17, 29, 41):
        evaluate(seed)
