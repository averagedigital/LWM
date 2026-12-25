"""Frozen question-conditioned token cache for MuSiQue-Ans."""
import argparse
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from loops.musique import SPAN, answers


def windows(ids, aliases):
    spans = set()
    offset = 0
    for tokens in ids:
        for answer in aliases:
            if 0 < len(answer) <= SPAN:
                for i, word in enumerate(tokens):
                    if word == answer[0] and tokens[i:i+len(answer)] == answer:
                        spans.add((offset+i, offset+i+len(answer)-1))
        offset += len(tokens)
    return sorted(spans)


def extract(start, end, lengths, offsets, texts):
    boundaries = list(accumulate(lengths))
    positions = torch.arange(len(start))
    group = torch.bucketize(positions, torch.tensor(boundaries), right=True)
    tails = F.pad(end, (0, SPAN-1), value=-torch.inf).unfold(0, SPAN, 1)
    groups = F.pad(group, (0, SPAN-1), value=-1).unfold(0, SPAN, 1)
    scores = (start[:, None]+tails).masked_fill(groups != group[:, None], -torch.inf)
    i, delta = divmod(scores.argmax().item(), SPAN)
    return texts[bisect_right(boundaries, i)][int(offsets[i][0]):int(offsets[i+delta][1])]


def texts(row):
    return [p["title"]+"\n"+p["paragraph_text"] for p in row["paragraphs"]]


def chunks(ids, kinds):
    """Sort encoder work by length, retaining the original document order."""
    order = sorted(range(len(ids)), key=lambda k: len(ids[k]))
    output = [None]*len(ids)
    batches = []
    offset = 0
    for begin in range(0, len(order), 96):
        indices = order[begin:begin+96]
        width = len(ids[indices[-1]])
        def pad(values):
            return torch.tensor([values[i]+[0]*(width-len(values[i])) for i in indices], dtype=torch.int32)
        batches.append((pad(ids), pad(kinds)))
        for seq, i in enumerate(indices):
            left = kinds[i].index(1)
            start = offset+seq*width
            output[i] = torch.arange(start+left, start+len(ids[i])-1, dtype=torch.int32)
        offset += len(indices)*width
    return batches, torch.cat(output)


@torch.no_grad()
def contextualize(packed, model, device):
    batches, index = packed
    states = []
    for ids, kinds in batches:
        tokens = ids.to(device)
        h = model(input_ids=tokens, token_type_ids=kinds.to(device),
                  attention_mask=tokens.ne(0)).last_hidden_state
        states.append(h.flatten(0, 1))
    return torch.cat(states).index_select(0, index.to(device))


def tokenize(rows, tokenizer):
    documents = [texts(r) for r in rows]
    owner = [i for i, docs in enumerate(documents) for _ in docs]
    docs = [text for group in documents for text in group]
    batch = tokenizer([rows[i]["question"] for i in owner], docs, truncation="only_second",
                      max_length=512, stride=32, return_overflowing_tokens=True,
                      return_offsets_mapping=True)
    ids = batch["input_ids"]
    kinds = batch["token_type_ids"]
    mapping = batch["overflow_to_sample_mapping"]
    pieces = [[] for _ in rows]
    for j in range(len(ids)):
        if len(ids[j]) <= 3 or kinds[j].count(1) < 2:
            raise ValueError("empty passage")
    for j, p in enumerate(mapping):
        left = kinds[j].index(1)
        pieces[owner[p]].append((p, ids[j][left:-1], batch["offset_mapping"][j][left:-1]))
    return chunks(ids, kinds), pieces, docs


def encode(rows, tokenizer, model, device):
    packed, parts, docs = tokenize(rows, tokenizer)
    return contextualize(packed, model, device), parts, docs


def swap_questions(rows):
    mid = len(rows)//2
    swapped = [dict(row, question=other["question"])
               for row, other in zip(rows, rows[mid:]+rows[:mid])]
    if any(a["question"].strip().lower() == b["question"].strip().lower()
           for a, b in zip(rows, swapped)):
        raise ValueError("question substitution left an unchanged question")
    return swapped


def cache(data, folder, output, shuffle=False, replay=False):
    from transformers import AutoTokenizer
    output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if not tokenizer.is_fast or not tokenizer.do_lower_case:
        raise ValueError("uncased fast tokenizer required")
    seen, questions = set(), set()
    for split in (("dev",) if shuffle else ("dev", "train")):
        lines = (data/f"musique_ans_v1.0_{split}.jsonl").read_text().splitlines()
        if shuffle:
            changed = swap_questions([json.loads(line) for line in lines])
        if split == "train":
            random.Random(307).shuffle(lines)
        matched = total = 0
        for b in range(0, len(lines), 32):
            rows = changed[b:b+32] if shuffle else [json.loads(line) for line in lines[b:b+32]]
            for r in rows:
                q = r["question"].strip().lower()
                if split == "dev":
                    seen.add(r["id"])
                    questions.add(q)
                elif r["id"] in seen or q in questions:
                    raise ValueError("overlapping splits")
            packed, parts, docs = tokenize(rows, tokenizer)
            metadata = []
            for row, pieces in zip(rows, parts):
                indices, ids, offsets = zip(*pieces)
                lengths = list(map(len, ids))
                aliases = tokenizer(answers(row), add_special_tokens=False)["input_ids"]
                spans = windows(ids, [a for a in aliases if tokenizer.unk_token_id not in a])
                matched += bool(spans)
                total += 1
                entry = dict(lengths=lengths, spans=spans, name=row["id"])
                if split == "dev" or replay:
                    entry.update(offsets=torch.tensor([pair for part in offsets for pair in part], dtype=torch.int32),
                                 texts=[docs[p] for p in indices], gold=answers(row))
                metadata.append(entry)
            if sum(sum(r["lengths"]) for r in metadata) != len(packed[1]):
                raise ValueError("inconsistent context lengths")
            torch.save((packed, metadata), output/f"{split}-{b//32:04}.pt")
            if b % 1024 == 0:
                print(split, total, matched, flush=True)
        print(split, total, matched, flush=True)
        (output/f"{split}.json").write_text(json.dumps(dict(total=total, matched=matched)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "folder", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--shuffle", action="store_true", help="replace dev questions only")
    parser.add_argument("--replay", action="store_true", help="retain training text for scoring decoded candidates")
    args = parser.parse_args()
    cache(args.data, args.folder, args.output, args.shuffle, args.replay)
