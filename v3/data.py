"""Two shuffled nodes per level. Each row has an ID, two references and an opcode."""
import torch
from torch.nn import functional as F

TASKS = ("pointer", "reach", "boolean", "binding", "program")


def batch(size, depth, seed, task=None, skips=False, *, answer_only=False):
    if depth < 1:
        raise ValueError("depth must be positive")
    g = torch.Generator().manual_seed(seed)
    n = 2 * (depth + 1)
    kind = torch.arange(size) % len(TASKS) if task is None else torch.full((size,), task)
    # Opcodes: false, true, copy, invert, xor, and, or.
    op = torch.full((size, n), 2)
    op[:, 0] = torch.randint(2, (size,), generator=g)
    op[:, 1] = 1 - op[:, 0]
    prev = 2 * torch.arange(depth)
    swap = torch.randint(2, (size, depth), generator=g)
    left = torch.zeros_like(op)
    left[:, 2::2] = prev + swap
    left[:, 3::2] = prev + 1 - swap
    # Fresh names can alias the same variable in the preceding scope.
    bind = kind == 3
    left[bind, 3::2] = prev + torch.randint(2, (int(bind.sum()), depth), generator=g)
    right = left.clone()
    # A single optional bridge between two paths to different terminals.
    reach = kind == 1
    op[reach, 2:] = 6
    bridge = torch.randint(2, n, (size,), generator=g)
    use = reach & (torch.rand(size, generator=g) < 0.5)
    right[use, bridge[use]] ^= 1
    gates = kind == 2
    op[gates, 2:] = torch.randint(3, 7, (int(gates.sum()), n-2), generator=g)
    right[gates, 2:] ^= 1
    # Two one-bit registers: update one, forward the other.
    program = kind == 4
    op[program, 2::2] = torch.randint(2, 5, (int(program.sum()), depth), generator=g)
    right[program, 2::2] ^= 1

    if skips:
        # Keep one full-depth path while the other operand can arrive earlier.
        levels = torch.arange(n) // 2
        older = (torch.rand(size, n, generator=g) * (2*levels-2).clamp_min(0)).long()
        choice = torch.rand(size, n, generator=g)
        eligible = (op >= 4) & (levels >= 2)
        left = torch.where(eligible & (choice < .2), older, left)
        right = torch.where(eligible & (choice >= .8), older, right)

    rows = torch.arange(size)
    values = op.clone()
    for i in range(2, n, 2):
        cols = slice(i, i+2)
        a = values.gather(1, left[:, cols])
        b = values.gather(1, right[:, cols])
        options = torch.stack((a, 1-a, a^b, a&b, a|b), -1)
        values[:, cols] = options.gather(2, (op[:, cols]-2).unsqueeze(-1)).squeeze(-1)

    keys = F.normalize(torch.randn(size, n, 32, generator=g), dim=-1)
    features = torch.cat((keys, keys[rows[:, None], left], keys[rows[:, None], right],
                          F.one_hot(op, 7).float()), -1)
    order = torch.rand(size, n, generator=g).argsort(1)
    query = n-2 + torch.randint(2, (size,), generator=g)
    if answer_only:
        return features[rows[:, None], order], (order == query[:, None]).long().argmax(1), values[rows, query]
    level = order // 2
    trace = torch.where(level <= torch.arange(depth+1)[:, None, None], values.gather(1, order), 2)
    return features[rows[:, None], order], trace, (order == query[:, None]).long().argmax(1)


def irregular(size, n, seed):
    """Unseen topology: each nonterminal can read any earlier node."""
    if n < 3:
        raise ValueError("two terminals and a query are required")
    g = torch.Generator().manual_seed(seed)
    op = torch.randint(2, 7, (size, n), generator=g)
    op[:, :2] = torch.tensor([0, 1])
    left, right = (torch.rand(2, size, n, generator=g) * torch.arange(n)).long()
    right = torch.where(op < 4, left, right)
    values = op.clone()
    depth = torch.zeros_like(op)
    rows = torch.arange(size)
    for i in range(2, n):
        j, k = left[:, i], right[:, i]
        a, b = values[rows, j], values[rows, k]
        values[:, i] = torch.stack((a, 1-a, a^b, a&b, a|b), 1)[rows, op[:, i]-2]
        depth[:, i] = 1 + torch.maximum(depth[rows, j], depth[rows, k])
    keys = F.normalize(torch.randn(size, n, 32, generator=g), dim=-1)
    x = torch.cat((keys, keys[rows[:, None], left], keys[rows[:, None], right],
                   F.one_hot(op, 7).float()), -1)
    order = torch.rand(size, n, generator=g).argsort(1)
    query = (order == n-1).long().argmax(1)
    return x[rows[:, None], order], values.gather(1, order), query, depth[:, -1]
