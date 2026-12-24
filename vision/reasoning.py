"""Small image-disjoint COCO reasoning benchmark with VQA v2 yes/no questions."""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import random
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F

from core.workspace import LatentWorkspace


def questions(objects):
    for name, points in objects.items():
        yield "count", f"how many {name}", min(len(points), 3)
        for vertical in ("top", "bottom"):
            for horizontal in ("left", "right"):
                present = any((x < .5) == (horizontal == "left") and
                              (y < .5) == (vertical == "top") for x, y in points)
                yield "quadrant", f"any {name} {vertical} {horizontal}", int(present)
    for a, b in permutations(objects, 2):
        if len(objects[a]) != len(objects[b]):
            yield "compare", f"more {a} than {b}", int(len(objects[a]) > len(objects[b]))
        if len(objects[a]) == len(objects[b]) == 1:
            xa, xb = objects[a][0][0], objects[b][0][0]
            if xa != xb:
                yield "left", f"is {a} left of {b}", int(xa < xb)


def balanced(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row[1]][row[3]].append(row)
    rng = random.Random(113)
    result = []
    for answers in groups.values():
        n = min(map(len, answers.values()))
        for group in answers.values():
            result.extend(rng.sample(group, n))
    return result


def read(root, archive, name):
    with ZipFile(root / archive) as z, z.open(name) as stream:
        return json.load(stream)


def examples(root):
    data = read(root, "annotations_trainval2017.zip", "annotations/instances_val2017.json")
    images = {r["id"]: r for r in data["images"]}
    if len(images) != 5000:
        raise ValueError("expected COCO val2017")
    names = {r["id"]: r["name"] for r in data["categories"]}
    objects = defaultdict(lambda: defaultdict(list))
    for ann in data["annotations"]:
        if not ann["iscrowd"]:
            i = ann["image_id"]
            x, y, w, h = ann["bbox"]
            objects[i][names[ann["category_id"]]].append(
                ((x+w/2)/images[i]["width"], (y+h/2)/images[i]["height"]))
    ids = sorted(images)
    rng = random.Random(113)
    rng.shuffle(ids)
    index = {i: j for j, i in enumerate(ids)}
    rows = []
    for i in ids:
        tasks = defaultdict(list)
        for item in questions(objects[i]):
            tasks[item[0]].append(item)
        for group in tasks.values():
            rows.extend((index[i], *q) for q in rng.sample(group, min(2, len(group))))
    human = read(root, "v2_Questions_Val_mscoco.zip", "v2_OpenEnded_mscoco_val2014_questions.json")
    text = {r["question_id"]: r["question"].lower().rstrip("?") for r in human["questions"]
            if r["image_id"] in index}
    answers = read(root, "v2_Annotations_Val_mscoco.zip", "v2_mscoco_val2014_annotations.json")
    for r in answers["annotations"]:
        answer = r["multiple_choice_answer"]
        if r["image_id"] in index and answer in ("yes", "no"):
            rows.append((index[r["image_id"]], "human", text[r["question_id"]], int(answer == "yes")))
    return ids, balanced([r for r in rows if r[0] < 4000]), balanced([r for r in rows if r[0] >= 4000])


def photos(root, ids):
    from PIL import Image
    result = []
    with ZipFile(root / "val2017.zip") as z:
        for i in ids:
            with z.open(f"val2017/{i:012d}.jpg") as stream, Image.open(stream) as im:
                rgb = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                result.append(torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8))
    return torch.stack(result).view(-1, 64, 64, 3).permute(0, 3, 1, 2).cuda().float()/127.5-1


def encode(rows, vocab):
    ids, tasks, texts, labels = zip(*rows)
    tokens = [[vocab.get(w, 1) for w in q.split()] for q in texts]
    if not all(tokens):
        raise ValueError("empty question")
    length = max(map(len, tokens))
    padded = [q+[0]*(length-len(q)) for q in tokens]
    groups = {k: torch.tensor([t == k for t in tasks], device="cuda") for k in sorted(set(tasks))}
    return (*[torch.tensor(v, device="cuda") for v in (ids, padded, labels)], groups)


class Reasoner(nn.Module):
    def __init__(self, kind, vocab):
        super().__init__()
        self.words = nn.Embedding(vocab, 32, padding_idx=0)
        self.question = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, 4)
        self.kind = kind
        if kind == "question":
            return
        self.image = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.GELU())
        self.position = nn.Parameter(torch.randn(64, 64)*.1)
        self.depth = {"one": 1, "four": 4, "transformer": 0}[kind]
        self.block = (LatentWorkspace(64, 16) if self.depth else
                      nn.TransformerEncoderLayer(64, 4, 320, dropout=0., batch_first=True))

    def forward(self, x, tokens):
        sequence = self.question(self.words(tokens))[0]
        last = (tokens.ne(0)*torch.arange(tokens.size(1), device=tokens.device)).amax(1)
        q = sequence[torch.arange(len(tokens), device=tokens.device), last]
        if self.kind == "question":
            return self.head(q)
        patches = self.image(x).flatten(2).transpose(1, 2)
        evidence = patches+self.position+q[:, None]
        h = self.block(evidence, self.depth) if self.depth else self.block(evidence)
        return self.head(h.mean(1))


@torch.inference_mode()
def accuracy(model, photos, data, swap):
    ids, tokens, labels, groups = data
    if swap:
        ids = 4000+(ids-4000+499)%1000
    z = torch.cat([model(photos[i], q) for i, q in zip(ids.split(256), tokens.split(256))])
    if not torch.isfinite(z).all():
        raise RuntimeError("nonfinite predictions")
    correct = z.argmax(1) == labels
    return {k: float(correct[g].float().mean()) for k, g in groups.items()}


def run(root, folder):
    folder.mkdir(exist_ok=False)
    ids, train, test = examples(root)
    vocab = {w: i+2 for i, w in enumerate(sorted({w for r in train for w in r[2].split()}))}
    images = photos(root, ids)
    idx, q, y, groups = encode(train, vocab)
    held = encode(test, vocab)
    print(json.dumps([{k: int(v.sum()) for k, v in g.items()} for g in (groups, held[-1])]), flush=True)
    for seed in (17, 29, 41):
        for kind in ("question", "transformer", "one", "four"):
            torch.manual_seed(seed)
            m = Reasoner(kind, len(vocab)+2).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=.002, fused=True)
            rng = torch.Generator(device="cuda").manual_seed(seed)
            for _ in range(10):
                for batch in torch.randperm(len(idx), generator=rng, device="cuda").split(256):
                    opt.zero_grad()
                    loss = F.cross_entropy(m(images[idx[batch]], q[batch]), y[batch])
                    loss.backward()
                    opt.step()
            m.eval()
            with (folder / f"{kind}-{seed}.pt").open("xb") as file:
                torch.save(dict(model=m.state_dict(), vocab=vocab), file)
            print(json.dumps(dict(seed=seed, kind=kind, scores=accuracy(m, images, held, False),
                                  swapped=accuracy(m, images, held, True))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    run(args.root, args.folder)
