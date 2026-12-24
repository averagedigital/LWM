"""Controlled Russian reading: explicit entity mentions, learned predicate meanings."""
import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.models import build


def examples(size, depth, seed, style):
    if size < 2 or size % 2 or not 0 <= depth <= 15 or style not in ("train", "new"):
        raise ValueError("use an even size, depth 0..15 and train or new style")
    rng = random.Random(seed)
    data = []
    for _ in range(size // 2):
        names = rng.sample(range(32), 2*(depth+1))
        bits = [rng.randrange(2), rng.randrange(2)]
        roots = bits.copy()
        lane = rng.randrange(2)
        order = list(range(len(names)))
        rng.shuffle(order)
        lines = []
        for i in range(2, len(names)):
            invert = rng.randrange(2)
            bits[i % 2] ^= invert
            verb = "инвертирует" if invert else "повторяет"
            if style == "train":
                lines.append(f"Лампа {names[i]} {verb} лампу {names[i-2]}")
            else:
                lines.append(f"Сейчас лампа {names[i]} {verb} сигнал лампы {names[i-2]}")
        for flip in range(2):
            facts = []
            for j in range(2):
                value = roots[j] ^ (flip if j == lane else 0)
                status = "горит" if value else "погасла"
                facts.append(f"Лампа {names[j]} {status}" if style == "train"
                             else f"Сейчас {status} лампа {names[j]}")
            text = ". ".join((facts + lines)[i] for i in order)
            data.append((text + f". Горит ли лампа {names[-2+lane]}?", bits[lane] ^ flip))
    return data


VOCAB = "лампа лампу лампы сейчас сигнал горит погасла повторяет инвертирует".split()


def parse(text):
    sentences = text.lower().split(". ")
    question = sentences.pop()
    if not question.startswith("горит ли лампа ") or not question.endswith("?"):
        raise ValueError("expected a lamp question")
    keys, words = [], []
    for s in sentences:
        tokens = s.split()
        ids = [int(t) for t in tokens if t.isdecimal()]
        if len(ids) not in (1, 2) or not all(0 <= i < 32 for i in ids):
            raise ValueError("expected one or two lamp numbers in 0..31")
        keys.append((ids[0], ids[-1]))
        words.append([VOCAB.index(t)+1 for t in tokens if not t.isdecimal()])
    names = [a for a, _ in keys]
    if len(set(names)) != len(names) or any(b not in names for _, b in keys):
        raise ValueError("duplicate or missing lamp")
    return keys, words, names.index(int(question.split()[-1][:-1]))


class Reader(nn.Module):
    def __init__(self, arity=False):
        super().__init__()
        self.arity = arity
        self.core = build("v4").requires_grad_(False)
        self.words = nn.Embedding(len(VOCAB)+1, 4, padding_idx=0)
        nn.init.zeros_(self.words.weight)

    def encode(self, texts):
        keys, words, query = zip(*(parse(s) for s in texts))
        device = self.words.weight.device
        width = max(len(w) for row in words for w in row)
        tokens = torch.tensor([[w + [0]*(width-len(w)) for w in row] for row in words], device=device)
        key, ref = F.one_hot(torch.tensor(keys, device=device), 32).float().unbind(2)
        scores = self.words(tokens).sum(2)
        if self.arity:
            unary = (key != ref).any(-1, keepdim=True)
            scores = scores.masked_fill(unary != (torch.arange(4, device=device) >= 2), -torch.inf)
        op = F.pad(scores.softmax(-1), (0, 3))
        x = torch.cat((key, ref, ref, op), -1)
        return x, torch.tensor(query, device=device)

    def forward(self, texts, rounds):
        x, query = self.encode(texts)
        logits, _ = self.core(x, rounds)
        return logits[-1, torch.arange(len(texts), device=x.device), query]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--arity", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.22)
    model = Reader(args.arity).cuda()
    model.core.load_state_dict(torch.load(args.folder / "v4.pt", map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(model.words.parameters(), lr=.05)
    for i in range(1200):
        d = 1 + i % min(4, 1 + i//200)
        if args.direct:
            d = i % min(5, 1 + i//200)
        texts, y = zip(*examples(48, d, args.seed*100000+i, "train"))
        loss = F.cross_entropy(model(texts, max(2, d+1)), torch.tensor(y, device="cuda"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 200 == 0:
            print(i, loss.item())
    suffix = "-arity" if args.arity else ""
    torch.save(model.words.state_dict(), args.folder / f"reader-{args.seed}-{int(args.direct)}{suffix}.pt")
    with torch.inference_mode():
        for d in (1, 4, 8, 15):
            for style in ("train", "new"):
                texts, y = zip(*examples(512, d, 41000000+args.offset+d, style))
                pred = model(texts, max(2, d+1)).argmax(-1).cpu()
                ok = pred == torch.tensor(y)
                print(d, style, int(ok.sum()), int(ok.view(-1, 2).all(1).sum()))
