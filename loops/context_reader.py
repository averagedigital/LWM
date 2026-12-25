"""Compare reasoners over a shared cache of frozen contextual tokens."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Adaptive
from core.dynamic import Population
from loops.contextual import contextualize, extract
from loops.musique import metric

MODES = ("base", "mlp", "transformer", "fixed", "dynamic", "stop", "active")
DEPTH_CONTROLS = {"mlp2": ("mlp", 2), "mlp4": ("mlp", 4),
                  "dynamic1": ("dynamic", 1), "dynamic2": ("dynamic", 2)}
SEEDS = (17, 29, 41)
BINS = 128
D = 64


def prepare(states, rows):
    lengths = [sum(r["lengths"]) for r in rows]
    if min(lengths) < 1 or sum(lengths) != len(states):
        raise ValueError("state and document lengths disagree")
    device = states.device
    n = len(rows)
    width = max(lengths)
    sizes = torch.tensor(lengths, device=device)
    doc = torch.arange(n, device=device).repeat_interleave(sizes, output_size=len(states))
    pos = torch.arange(len(states), device=device)-(sizes.cumsum(0)-sizes)[doc]
    bins = doc*BINS+pos*BINS//sizes[doc]
    sums = torch.zeros(n*BINS, states.size(-1), device=device).index_add_(0, bins, states.float())
    counts = torch.zeros(n*BINS, device=device).index_add_(0, bins, torch.ones_like(bins, dtype=torch.float))
    blocks = (sums/counts.clamp_min(1)[:, None]).view(n, BINS, -1)
    valid = [i for i, r in enumerate(rows) if r["spans"]]
    k = max((len(r["spans"]) for r in rows), default=0)
    gold = [rows[i]["spans"]+[(-1, -1)]*(k-len(rows[i]["spans"])) for i in valid]
    return dict(blocks=blocks, bins=bins, states=states, index=doc*width+pos,
                shape=(n, width), gold=torch.tensor(gold, device=device),
                labeled=torch.tensor(valid, dtype=torch.long, device=device))


def loss(logits, data):
    if not len(data["labeled"]):
        raise ValueError("no labeled questions in this batch")
    n, width = data["shape"]
    scores = logits.float().new_full((n*width, 2), -torch.inf)
    scores.index_copy_(0, data["index"], logits.float())
    a, b = scores.view(n, width, 2)[data["labeled"]].log_softmax(1).unbind(-1)
    i, j = data["gold"].unbind(-1)
    logp = a.gather(1, i.clamp_min(0))+b.gather(1, j.clamp_min(0))
    return -logp.masked_fill(i < 0, -torch.inf).logsumexp(1).mean()


class Model(nn.Module):
    def __init__(self, mode, normalize=False):
        super().__init__()
        mode, self.limit = DEPTH_CONTROLS.get(mode, (mode, 1 if mode in ("base", "mlp", "transformer") else 4))
        self.mode = mode
        self.normalize = normalize
        self.project = nn.Linear(384, D)
        self.head = nn.Linear(D, 2)
        if mode == "base":
            return
        self.norm = nn.LayerNorm(D)
        self.mix = nn.Linear(D, D)
        if mode == "mlp":
            self.block = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, D))
        elif mode == "transformer":
            self.block = nn.Sequential(*(nn.TransformerEncoderLayer(
                D, 4, 112, batch_first=True, dropout=0., norm_first=True) for _ in range(2)))
        elif mode in ("fixed", "dynamic", "stop", "active"):
            self.core = Adaptive(D, D, slots=4)
            self.population = Population(D, 8)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
        else:
            raise ValueError(mode)

    def workspace(self, x, rounds, trace=None):
        h = self.core.seed.expand(len(x), -1, -1)
        valid = torch.ones_like(h[..., 0], dtype=torch.bool)
        survival = x.new_ones(len(x), 1)
        result = 0.
        depth = 0.
        evidence = x
        for t in range(4):
            h, _, _ = self.core.advance(evidence, h, False, valid)
            votes = self.core.critic(h).masked_fill(~valid[..., None], -torch.inf).softmax(1)
            center = (votes*h).sum(1)
            score = (x @ h.transpose(1, 2))/D**.5
            out = score.masked_fill(~valid[:, None], -torch.inf).softmax(-1) @ h
            if trace is not None:
                trace.append((out.float(), center))
            depth = depth+survival
            if t+1 == self.limit or rounds == t+1:
                return result+survival[..., None]*out, depth[:, 0]
            if rounds is None and self.mode in ("stop", "active"):
                spread = (votes*(h-center[:, None]).square()).sum(1)
                logits = self.core.stop(torch.cat((center, spread), 1))
                halt = logits.softmax(1)[:, 1:] if self.training else (logits[:, 1:] > logits[:, :1]).float()
                result = result+(survival*halt)[..., None]*out
                survival = survival*(1-halt)
            if self.mode == "active":
                relevance = (x*center[:, None]).sum(-1)/D**.5
                values, ids = relevance.topk(32, dim=1)
                evidence = x.gather(1, ids[..., None].expand(-1, -1, D))*values.sigmoid()[..., None]
            if self.mode != "fixed":
                h, valid, _, _ = self.population(h, valid)

    def forward(self, data, rounds=None):
        if rounds is not None and (rounds not in range(self.limit+1) or self.training
                                   or (rounds and self.limit == 1 and self.mode != "dynamic")):
            raise ValueError("forced depth requires evaluation and a supported round count")
        tokens = self.project(data["states"])
        depth = tokens.new_zeros(data["shape"][0])
        if self.mode != "base" and rounds != 0:
            x = self.norm(self.project(data["blocks"]))
            if self.mode in ("mlp", "transformer"):
                context = self.block(x)
                steps = rounds or self.limit
                for _ in range(1, steps):
                    context = context+self.block(F.layer_norm(x+context, (D,)))
                depth = depth+steps
            else:
                context, depth = self.workspace(x.float(), rounds)
            tokens = self.condition(tokens, context, data["bins"])
        return self.head(F.gelu(tokens)), depth

    def condition(self, tokens, context, bins):
        residual = self.mix(context)
        if self.normalize:
            residual = F.layer_norm(residual.float(), (D,)).to(tokens.dtype)
        return tokens+residual.flatten(0, 1)[bins]

    @torch.no_grad()
    def trace(self, data):
        if self.training or self.limit != 4:
            raise ValueError("expected a four-round workspace in evaluation mode")
        tokens = self.project(data["states"])
        outputs = []
        self.workspace(self.norm(self.project(data["blocks"])).float(), self.limit, outputs)
        return [(self.head(F.gelu(self.condition(tokens, context, data["bins"]))), center)
                for context, center in outputs]


def excluded(rows, cut):
    ids = {x["id"] for x in rows[cut:]}
    questions = {x["question"].strip().lower() for x in rows[cut:]}
    return {i for i, x in enumerate(rows[:cut])
            if x["id"] in ids or x["question"].strip().lower() in questions}


def split(data, cache):
    lines = (data/"musique_ans_v1.0_train.jsonl").read_text().splitlines()
    random.Random(307).shuffle(lines)
    rows = []
    for line in lines:
        r = json.loads(line)
        rows.append(dict(id=r["id"], question=r["question"]))
    batches = sorted(cache.glob("train-*.pt"))
    if len(batches) != (len(rows)+31)//32 or not (cache/"train.json").exists():
        raise ValueError("incomplete contextual cache")
    cut = (len(batches)-32)*32
    return batches[:-32], batches[-32:], excluded(rows, cut), rows


def read_batch(path, skip, rows, encoder):
    packed, meta = torch.load(path, weights_only=True, map_location="cpu")
    states = contextualize(packed, encoder, "cuda")
    begin = int(path.stem.split("-")[-1])*32
    for i, r in enumerate(meta, begin):
        if rows and rows[i]["id"] != r["name"]:
            raise ValueError("cache order mismatch")
        if i in skip:
            r["spans"] = []
    return prepare(states, meta), meta


def train(data, cache, out, encoder, normalize, modes=MODES):
    out.mkdir(parents=True)
    (out/"config.json").write_text(json.dumps(dict(normalize=normalize, modes=list(modes))))
    train_files, held, skip, rows = split(data, cache)
    print("batches", len(train_files), len(held), "overlap excluded", len(skip), flush=True)
    models, optimizers, best = {}, {}, {}
    for seed in SEEDS:
        for mode in modes:
            torch.manual_seed(seed)
            m = Model(mode, normalize).cuda()
            key = f"{seed}-{mode}"
            models[key] = m
            optimizers[key] = torch.optim.AdamW(m.parameters(), lr=.0006, fused=True)
            best[key] = float("inf")
    for epoch in range(3):
        order = train_files.copy()
        random.Random(301+epoch).shuffle(order)
        for phase, files in (("train", order), ("held", held)):
            before = perf_counter()
            training = phase == "train"
            totals = {k: torch.zeros((), device="cuda") for k in models}
            for m in models.values():
                m.train(training)
            count = 0
            for i, path in enumerate(files):
                x, _ = read_batch(path, skip, rows, encoder)
                n = len(x["labeled"])
                count += n
                for key, model in models.items():
                    opt = optimizers[key]
                    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16):
                        scores, _ = model(x)
                        value = loss(scores, x)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        value.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
                        opt.step()
                    totals[key] += value.detach()*n
                if i % 100 == 0:
                    torch.cuda.synchronize()
                    print(epoch, phase, i, count, round(perf_counter()-before, 1),
                          round(torch.cuda.max_memory_reserved()/2**30, 2), flush=True)
                    if not torch.isfinite(torch.stack(list(totals.values()))).all():
                        raise ValueError("nonfinite objective")
            summary = {k: float(v)/count for k, v in totals.items()}
            (out/f"{phase}-{epoch}.json").write_text(json.dumps(summary, allow_nan=False))
            if not training:
                for key, value in summary.items():
                    if value < best[key]:
                        best[key] = value
                        torch.save(models[key].state_dict(), out/f"{key}.pt")
            print(epoch, phase, count, round(perf_counter()-before, 1), flush=True)


def predictions(scores, depth, metadata):
    scores = scores.float().cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite predictions")
    splits = scores.split([sum(r["lengths"]) for r in metadata])
    rows = []
    for logits, steps, r in zip(splits, depth.tolist(), metadata):
        answer = extract(*logits.unbind(-1), r["lengths"], r["offsets"], r["texts"])
        rows.append([r["name"], answer, *metric(answer, r["gold"]), int(steps)])
    return rows


@torch.no_grad()
def evaluate(cache, weights, output, encoder, depths=False):
    output.mkdir(parents=True)
    total = json.loads((cache/"dev.json").read_text())["total"]
    config = json.loads((weights/"config.json").read_text())
    models, results = {}, {}
    for mode in config.pop("modes", MODES):
        if depths and mode == "base":
            continue
        for seed in SEEDS:
            key = f"{seed}-{mode}"
            model = Model(mode, **config)
            model.load_state_dict(torch.load(weights/f"{key}.pt", map_location="cpu", weights_only=True))
            model.cuda().eval()
            counts = [0] if mode in ("mlp", "transformer") else range(model.limit+1)
            for rounds in counts if depths else [None]:
                name = f"{key}-{rounds}" if depths else key
                models[name] = model, rounds
                results[name] = []
    for path in sorted(cache.glob("dev-*.pt")):
        x, meta = read_batch(path, set(), None, encoder)
        for key, (model, rounds) in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, steps = model(x, rounds)
            results[key].extend(predictions(scores, steps, meta))
    for key, rows in results.items():
        if len(rows) != total:
            raise ValueError("incomplete evaluation")
        summary = {k: sum(r[i] for r in rows)/total for k, i in [("em", 2), ("f1", 3), ("steps", 4)]}
        print(key, summary, flush=True)
        (output/f"{key}.json").write_text(json.dumps(dict(summary, rows=rows), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluate", type=Path, help="evaluate existing checkpoints into a new directory")
    parser.add_argument("--depths", action="store_true", help="force read depths on existing weights")
    parser.add_argument("--normalize", action="store_true", help="train with unit-scale context residuals")
    parser.add_argument("--controls", action="store_true", help="train matched MLP and Population depth controls")
    args = parser.parse_args()
    if args.depths and not args.evaluate:
        parser.error("--depths requires --evaluate")
    if (args.normalize or args.controls) and args.evaluate:
        parser.error("evaluation takes its settings from the checkpoint directory")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    from transformers import AutoModel
    encoder = AutoModel.from_pretrained(args.encoder, local_files_only=True, use_safetensors=True,
                                        add_pooling_layer=False).eval().requires_grad_(False)
    encoder.bfloat16().cuda()
    if args.evaluate is None:
        modes = ("mlp", *DEPTH_CONTROLS) if args.controls else MODES
        train(args.data, args.cache, args.output, encoder, args.normalize, modes)
    evaluate(args.cache, args.output, args.evaluate or args.output/"dev", encoder, args.depths)
