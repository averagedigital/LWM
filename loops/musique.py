"""Small extractive readers for MuSiQue-Ans with a shared word-level interface."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import random
from pathlib import Path
import re
import string
from time import perf_counter
from typing import NamedTuple
from zlib import crc32

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Adaptive
from core.dynamic import Population

MODES = ("mlp", "transformer", "full", "fixed", "one")
WORD = re.compile(r"\w+")
SPAN = 16
WIDTH = 16
VOCAB = 16384


class Input(NamedTuple):
    question: list
    words: list
    groups: list
    texts: list


def encode(row):
    question = WORD.findall(row["question"])
    words, groups, texts = [], [], []
    for i, p in enumerate(row["paragraphs"], 1):
        text = p["title"]+"\n"+p["paragraph_text"]
        tokens = WORD.findall(text)
        words.extend(tokens)
        groups.extend([i]*len(tokens))
        texts.append(text)
    if not words or not question or len(texts) > 20:
        raise ValueError("expected question and 1..20 nonempty contexts")
    return Input(question, words, groups, texts)


def answers(row):
    return [row["answer"], *row["answer_aliases"]]


def labels(x, row):
    spans = set()
    words = [w.lower() for w in x.words]
    for answer in answers(row):
        tokens = WORD.findall(answer.lower())
        if not 0 < len(tokens) <= SPAN:
            continue
        for i, w in enumerate(words):
            if w == tokens[0] and words[i:i+len(tokens)] == tokens:
                j = i+len(tokens)-1
                if x.groups[i] == x.groups[j]:
                    spans.add((i, j))
    return sorted(spans)


@lru_cache(maxsize=200000)
def index(word):
    return 1+crc32(word.encode()) % VOCAB


def pack(xs):
    def pad(rows):
        n = max(map(len, rows))
        return torch.tensor([r+[0]*(n-len(r)) for r in rows], dtype=torch.long)
    q = pad([list(map(index, x.question)) for x in xs])
    words = pad([list(map(index, x.words)) for x in xs])
    return q, words, pad([x.groups for x in xs])


def metric(prediction, gold):
    def normalized(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()
    a = normalized(prediction)
    em = f1 = 0
    for target in gold:
        b = normalized(target)
        shared = sum((Counter(a) & Counter(b)).values())
        em = max(em, int(a == b))
        f1 = max(f1, 2*shared/(len(a)+len(b)) if a or b else 1.)
    return em, f1


def decode(start, end, group, xs):
    if not torch.isfinite(start[group > 0]).all() or not torch.isfinite(end[group > 0]).all():
        raise ValueError("nonfinite span score")
    tails = F.pad(end, (0, SPAN-1), value=-torch.inf).unfold(1, SPAN, 1)
    ids = F.pad(group, (0, SPAN-1)).unfold(1, SPAN, 1)
    same = (ids == group[..., None]) & (ids != 0)
    scores = (start[..., None]+tails).masked_fill(~same, -torch.inf)
    best = scores.flatten(1).argmax(1).tolist()
    results = []
    for x, choice in zip(xs, best):
        i, delta = divmod(choice, SPAN)
        p = x.groups[i]
        offset = i-x.groups.index(p)
        text = x.texts[p-1]
        matches = list(WORD.finditer(text))
        results.append(text[matches[offset].start():matches[offset+delta].end()])
    return results


class Reader(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        d = WIDTH
        self.words = nn.Embedding(VOCAB+1, d, padding_idx=0)
        self.encode = nn.Linear(3*d, d)
        self.span = nn.Linear(2*d, 2*d)
        self.local = nn.Linear(d, 6)
        self.rank = nn.Linear(d, d)
        if mode == "mlp":
            self.block = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, d))
        elif mode == "transformer":
            self.block = nn.Sequential(*(nn.TransformerEncoderLayer(
                d, 4, 64, dropout=0., batch_first=True) for _ in range(2)))
        elif mode in ("full", "fixed", "one", "full4", "fixed4"):
            self.core = Adaptive(d, d, slots=4)
            self.population = Population(d, 8)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
        else:
            raise ValueError(mode)

    def workspace(self, evidence, ablate):
        if self.mode == "mlp":
            return self.block(evidence).mean(1)
        if self.mode == "transformer":
            return self.block(evidence).mean(1)
        h = self.core.seed.expand(len(evidence), -1, -1)
        valid = torch.ones_like(h[..., 0], dtype=torch.bool)
        rounds = 1 if self.mode == "one" or ablate == "one" else 4
        survival = 1.
        result = 0.
        for t in range(rounds):
            x = torch.zeros_like(evidence) if t and ablate == "once" else evidence
            h, _, _ = self.core.advance(x, h, False, valid)
            votes = self.core.critic(h)
            if ablate == "vote":
                votes = torch.zeros_like(votes)
            votes = votes.masked_fill(~valid[..., None], -torch.inf).softmax(1)
            center = (votes*h).sum(1)
            spread = (votes*(h-center[:, None]).square()).sum(1)
            stop = self.core.stop(torch.cat((center, spread), 1))
            halt = stop.softmax(1)[:, 1:] if self.training else (stop[:, 1:] > stop[:, :1]).float()
            if ablate == "stop" or self.mode in ("full4", "fixed4"):
                halt = 0.
            if t == rounds-1:
                return result+survival*center
            result = result+survival*halt*center
            survival = survival*(1-halt)
            if self.mode in ("full", "full4") and ablate != "population":
                h, valid, _, _ = self.population(h, valid)

    def forward(self, question, words, group, ablate=None):
        tokens = self.words(words)
        q = self.words(question).sum(1)/question.ne(0).sum(1, keepdim=True).sqrt()
        b, _, d = tokens.shape
        sums = tokens.new_zeros(b, 21, d).scatter_add_(1, group[..., None].expand_as(tokens), tokens)
        counts = tokens.new_zeros(b, 21).scatter_add_(1, group, torch.ones_like(group, dtype=tokens.dtype))
        p = sums[:, 1:]/counts[:, 1:, None].clamp_min(1).sqrt()
        evidence = self.encode(torch.cat((p, q[:, None].expand_as(p), p*q[:, None]), -1)).tanh()
        state = torch.zeros_like(q) if ablate == "bypass" else self.workspace(evidence, ablate)
        query = self.span(torch.cat((q, state), 1)).reshape(b, d, 2)
        rank = (evidence*self.rank(state)[:, None]).sum(-1)
        offset = F.pad(rank, (1, 0)).gather(1, group)
        if ablate == "rank":
            offset = torch.zeros_like(offset)
        local, left, right = self.local(tokens).chunk(3, -1)
        adjacent = (group[:, 1:] == group[:, :-1])[..., None]
        local = local+F.pad(left[:, :-1]*adjacent, (0, 0, 1, 0))+F.pad(right[:, 1:]*adjacent, (0, 0, 0, 1))
        if ablate == "local":
            local = torch.zeros_like(local)
        logits = local+tokens @ query+offset[..., None]
        return logits.masked_fill(group[..., None] == 0, -torch.inf).unbind(-1)


def span_loss(scores, spans):
    start, end = [s.log_softmax(1) for s in scores]
    count = max(map(len, spans))
    pairs = torch.tensor([s+[(-1, -1)]*(count-len(s)) for s in spans])
    i, j = pairs.unbind(-1)
    logp = start.gather(1, i.clamp_min(0))+end.gather(1, j.clamp_min(0))
    return -logp.masked_fill(i < 0, -torch.inf).logsumexp(1).mean()


def validation(data):
    dev = []
    for line in (data/"musique_ans_v1.0_dev.jsonl").open():
        row = json.loads(line)
        dev.append((encode(row), answers(row), row["id"]))
    test = []
    for i in range(0, len(dev), 32):
        xs, gold, names = zip(*dev[i:i+32])
        test.append((pack(xs), xs, gold, names))
    return test


def load(data):
    test = validation(data)
    ids = {name for _, _, _, names in test for name in names}
    questions = {tuple(w.lower() for w in x.question) for _, xs, _, _ in test for x in xs}
    lines = (data/"musique_ans_v1.0_train.jsonl").read_text().splitlines()
    random.Random(307).shuffle(lines)
    train, batch, targets = [], [], []
    for line in lines:
        row = json.loads(line)
        x = encode(row)
        if row["id"] in ids or tuple(w.lower() for w in x.question) in questions:
            raise ValueError("overlapping train/dev questions")
        gold = labels(x, row)
        if gold:
            batch.append(x)
            targets.append(gold)
        if len(batch) == 32:
            train.append((pack(batch), targets))
            batch, targets = [], []
    if batch:
        train.append((pack(batch), targets))
    return train, test


@torch.no_grad()
def evaluate(m, test, ablate=None):
    rows = []
    start = perf_counter()
    for (q, w, g), xs, gold, names in test:
        if ablate == "shuffle":
            q = q.roll(1, 0)
        scores = m(q, w, g, ablate)
        predictions = decode(*scores, g, xs)
        for name, pred, refs in zip(names, predictions, gold):
            rows.append([name, pred, *metric(pred, refs)])
    return dict(em=sum(r[2] for r in rows)/len(rows), f1=sum(r[3] for r in rows)/len(rows),
                ms=(perf_counter()-start)*1000/len(rows), rows=rows)


def restore(path, mode):
    m = Reader(mode)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return m.eval()


@torch.inference_mode()
def predict(m, row):
    x = encode(row)
    q, words, group = pack([x])
    return decode(*m(q, words, group), group, [x])[0]


def run(data, output, modes=MODES):
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    train, test = load(data)
    print("train", sum(len(y) for _, y in train), flush=True)
    for seed in (17, 29, 41):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))
        for mode in modes:
            torch.manual_seed(seed)
            m = Reader(mode)
            opt = torch.optim.AdamW(m.parameters(), lr=.003)
            start = perf_counter()
            for idx in order:
                x, y = train[idx]
                loss = span_loss(m(*x), y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            seconds = perf_counter()-start
            m.eval()
            torch.save(m.state_dict(), output/f"{seed}-{mode}.pt")
            for case in (None, "shuffle"):
                row = evaluate(m, test, case)
                row.update(seconds=seconds, parameters=sum(p.numel() for p in m.parameters()))
                tag = f"{seed}-{mode}" + ("-shuffle" if case else "")
                (output/f"{tag}.json").write_text(json.dumps(row, allow_nan=False))
                print(tag, round(seconds, 1), round(row["em"]*100, 2), round(row["f1"]*100, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--force-four", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, ("full4", "fixed4") if args.force_four else MODES)
