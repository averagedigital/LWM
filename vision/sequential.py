"""Paired grid tasks and sequential recall with a shared recurrent workspace."""
import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn

from core.adaptive import Transition
from core.dynamic import Population

TASKS = ("maze", "connected", "logic", "spatial", "matching", "stream")


def distances(open_cells, start):
    queue = [start]
    dist = {start: 0}
    for p in queue:
        for q in (p-9, p+9, p-1, p+1):
            if q in open_cells and q not in dist and abs(q%9-p%9) <= 1:
                queue.append(q)
                dist[q] = dist[p]+1
    return dist


def pair(name, hard, rng):
    board = torch.zeros(4, 81)
    cells = range(81)
    if name in ("maze", "connected"):
        # Match Manhattan distance so a straight-line shortcut cannot pick an exit.
        for _ in range(1000):
            free = set(rng.sample(cells, 50))
            s = rng.choice(sorted(free))
            d = distances(free, s)
            gap = lambda p: abs(s//9-p//9)+abs(s%9-p%9)
            near = [p for p in d if (d[p] >= 9 if hard else 3 <= d[p] <= 7)]
            rng.shuffle(near)
            for a in near:
                others = [p for p in sorted(free) if gap(a) == gap(p) and
                          (p not in d if name == "connected" else p in d and d[p] > d[a])]
                if others:
                    b = rng.choice(others)
                    break
            else:
                continue
            board[0, sorted(free)] = 1
            break
        else:
            raise RuntimeError("no matched paths")
    elif name == "spatial":
        def square(p):
            return (s//9-p//9)**2 + (s%9-p%9)**2
        while True:
            s, a, b = rng.sample(cells, 3)
            diff = square(b)-square(a)
            if (0 < diff <= 4 if hard else diff >= 12):
                break
        board[0, rng.sample(cells, 20)] = 1
    elif name == "matching":
        order = rng.sample(range(9), 9)
        for i, j in zip(order, order[1:]+order[:1]):
            board[0, 9*i+j] = 1
        hops = 5 if hard else 2
        s, a = order[0], order[hops]
        b = rng.choice([j for j in order[1:] if j != a])
        board[1, 9*hops+s] = 1
    elif name == "logic":
        board[0, rng.sample(cells, 40)] = 1
        marked = rng.sample(cells, 5 if hard else 2)
        board[1, marked] = 1
        other = board.clone()
        j = rng.choice([i for i in cells if i not in marked and board[0, i] != board[0, marked[0]]])
        other[0, [marked[0], j]] = board[0, [j, marked[0]]]
        return board, other, int(board[0, marked].sum())%2
    else:
        bits = [rng.randrange(2) for _ in range(8)]
        if not hard:
            bits[1:7] = [0]*6
        board[0, :8] = torch.tensor(bits)
        board[0].view(9, 9)[1:, :8] = torch.tensor([[rng.randrange(2) for _ in range(8)] for _ in range(8)])
        other = board.clone()
        other[0, 0] = 1-bits[0]
        return board, other, int(bits[0] == bits[-1])
    if name != "matching":
        board[1, s] = 1
    board[2, a] = board[3, b] = 1
    return board, board[[0, 1, 3, 2]], 1


def dataset(pairs, seed, hard, seen):
    rng = random.Random(seed)
    boards, tasks, labels = [], [], []
    for i, name in enumerate(TASKS):
        for _ in range(pairs):
            for _ in range(100):
                left, right, y = pair(name, hard, rng)
                keys = {(name, bytes(b[0].byte().tolist())) for b in (left, right)}
                if seen.isdisjoint(keys):
                    seen.update(keys)
                    break
            else:
                raise RuntimeError("exhausted unique boards")
            if rng.randrange(2):
                left, right, y = right, left, 1-y
            boards.extend((left, right))
            tasks.extend((i, i))
            labels.extend((y, 1-y))
    return torch.stack(boards).view(-1, 4, 9, 9), torch.tensor(tasks), torch.tensor(labels)


class Sequential(nn.Module):
    def __init__(self, mode, *, open_init=False):
        super().__init__()
        self.dynamic = mode == "dynamic"
        self.row = nn.Sequential(nn.Linear(36, 64), nn.GELU(), nn.Linear(64, 64))
        self.position = nn.Parameter(torch.randn(9, 64)*.1)
        self.task = nn.Embedding(len(TASKS), 64)
        self.bit = nn.Linear(9, 64)
        self.time = nn.Parameter(torch.randn(8, 64)*.1)
        self.core = Transition(64, 4)
        if open_init:
            with torch.no_grad():
                self.core.activate.bias[1] += 1
        self.population = Population(64, 16)
        self.head = nn.Linear(64, 2)

    def frames(self, x, task):
        rows = self.row(x.transpose(1, 2).flatten(2)) + self.position
        stream = self.bit(x[:, 0, :, :8].transpose(1, 2)) + self.time
        mask = task == TASKS.index("stream")
        evidence = torch.where(mask[:, None, None, None], stream[:, :, None], rows[:, None])
        return evidence + self.task(task)[:, None, None]

    def trace(self, x, task, rounds, *, last_only=False):
        evidence = self.frames(x, task)
        h = self.core.seed.expand(len(x), -1, -1)
        valid = torch.ones_like(h[..., 0], dtype=torch.bool)
        for i in range(rounds):
            h, _, _ = self.core.advance(evidence[:, -1 if last_only else i], h, False, valid)
            mean = (h*valid[..., None]).sum(1)/valid.sum(1, keepdim=True)
            yield self.head(mean)
            if self.dynamic and i+1 < rounds:
                h, valid, _, _ = self.population(h, valid)


def measure(pred, y):
    correct = pred == y
    return [correct.float().mean().item(), correct.reshape(-1, 2).all(1).float().mean().item()]


@torch.inference_mode()
def evaluate(m, data, depth):
    x, task, y = data
    batches = [torch.stack(list(m.trace(b, k, depth, last_only=depth == 1)), 1)
               for b, k in zip(x.split(256), task.split(256))]
    logits = torch.cat(batches)
    if not logits.isfinite().all():
        raise RuntimeError("invalid predictions")
    return {name: [measure(t.argmax(1), y[task == i]) for t in logits[task == i].unbind(1)]
            for i, name in enumerate(TASKS)}


def run(folder, open_init=False):
    folder.mkdir(exist_ok=False)
    seen = set()
    train, test, hard = [[t.cuda() for t in dataset(n, seed, long, seen)]
                         for n, seed, long in [(2048, 113, False), (512, 114, False), (512, 115, True)]]
    x, task, y = train
    for seed in (17, 29, 41):
        for mode, depth in (("fixed", 1), ("fixed", 8), ("dynamic", 8)):
            torch.manual_seed(seed)
            m = Sequential(mode, open_init=open_init).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=.002, fused=True)
            rng = torch.Generator(device=x.device).manual_seed(seed)
            for _ in range(10):
                for ids in torch.randperm(len(x), device=x.device, generator=rng).split(256):
                    opt.zero_grad()
                    for z in m.trace(x[ids], task[ids], depth, last_only=depth == 1):
                        pass
                    loss = nn.functional.cross_entropy(z, y[ids])
                    loss.backward()
                    opt.step()
                if not loss.isfinite():
                    raise RuntimeError("nonfinite loss")
            m.eval()
            with (folder/f"{mode}-{depth}-{seed}.pt").open("xb") as file:
                torch.save(m.state_dict(), file)
            print(json.dumps(dict(mode=mode, seed=seed, depth=depth, test=evaluate(m, test, depth),
                                  hard=evaluate(m, hard, depth))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.cuda.set_per_process_memory_fraction(.25)
    parser.add_argument("--open-init", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.open_init)
