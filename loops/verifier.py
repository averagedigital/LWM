"""Replay frozen MuSiQue readers and compare answer revisions."""
import argparse
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from loops.context_reader import Model, SEEDS, read_batch, split
from loops.musique import SPAN, metric


def candidates(trace, data, meta):
    """Decode all rounds, retaining the first maximum as in contextual.extract."""
    scores = torch.stack([z.float() for z, _ in trace])
    device = scores.device
    n, width = data["shape"]
    index = data["index"]
    lengths = [j for r in meta for j in r["lengths"]]
    groups = torch.arange(len(lengths), device=device).repeat_interleave(
        torch.tensor(lengths, device=device), output_size=len(index))
    legal = F.pad(groups, (0, SPAN-1), value=-1).unfold(0, SPAN, 1) == groups[:, None]
    start, end = scores.unbind(-1)
    tails = F.pad(end, (0, SPAN-1), value=-torch.inf).unfold(1, SPAN, 1)
    best, delta = (start[..., None]+tails).masked_fill(~legal, -torch.inf).max(-1)

    def grid(values):
        buf = scores.new_full((len(trace), n*width), -torch.inf)
        return buf.index_copy_(1, index, values).view(len(trace), n, width)

    values = grid(best)
    peak, pos = values.max(-1)
    runner = values.scatter(2, pos[..., None], -torch.inf).amax(-1)
    gap = peak-runner.where(runner.isfinite(), peak)
    logp = peak-grid(start).logsumexp(-1)-grid(end).logsumexp(-1)
    base = torch.tensor([0, *accumulate(sum(r["lengths"]) for r in meta[:-1])], device=device)
    first = pos+base
    last = first+delta.gather(1, first)
    steps = torch.arange(len(trace), device=device)[:, None].expand_as(peak)
    features = torch.cat((torch.stack((logp, gap, last-first, steps), -1),
                          torch.stack([h.float() for _, h in trace]),
                          data["states"][first].float(), data["states"][last].float()), -1)
    positions = torch.stack((pos, last-base), -1).transpose(0, 1).tolist()
    answers = []
    for r, pairs in zip(meta, positions, strict=True):
        bounds = list(accumulate(r["lengths"]))
        offsets = r["offsets"]
        answers.append([r["texts"][bisect_right(bounds, i)][int(offsets[i, 0]):int(offsets[j, 1])]
                        for i, j in pairs])
    return features.transpose(0, 1).cpu(), answers


def evidence_batch(blocks, meta, keep, ids):
    if [meta[i]["name"] for i in keep] != ids:
        raise ValueError("evidence and trajectory order disagree")
    return blocks[keep].cpu()


@torch.no_grad()
def replay(data, cache, folder, weights, output, evidence_for=None):
    from transformers import AutoModel
    train, held, skip, rows = split(data, cache)
    output.mkdir(parents=True)
    encoder = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                        add_pooling_layer=False).eval().bfloat16().cuda()
    models = {}
    refs = {}
    for kind in (() if evidence_for else ("stop", "dynamic")):
        for seed in SEEDS:
            key = f"{seed}-{kind}"
            m = Model(kind, normalize=json.loads((weights/"config.json").read_text())["normalize"])
            m.load_state_dict(torch.load(weights/f"{key}.pt", map_location="cpu", weights_only=True))
            models[key] = m.cuda().eval()
            refs[key] = [json.loads((weights/"depths"/f"{key}-{t}.json").read_text())["rows"]
                         for t in range(1, 5)]
    before = perf_counter()
    for phase, files in (("dev", sorted(cache.glob("dev-*.pt"))), ("held", held), ("train", train)):
        count = 0
        dest = output/phase
        dest.mkdir()
        for b, path in enumerate(files):
            x, meta = read_batch(path, skip, rows if phase != "dev" else None, encoder)
            keep = list(range(len(meta))) if phase == "dev" else x["labeled"].tolist()
            batch = {"ids": [meta[i]["name"] for i in keep]}
            if evidence_for:
                ids = torch.load(evidence_for/phase/path.name, weights_only=True)["ids"]
                batch["blocks"] = evidence_batch(x["blocks"], meta, keep, ids).bfloat16()
            for key, model in models.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    trace = model.trace(x)
                features, texts = candidates(trace, x, meta)
                if not features.isfinite().all():
                    raise ValueError(f"nonfinite features in {key}")
                answers = [texts[i] for i in keep]
                targets = [[metric(a, meta[i]["gold"]) for a in texts[i]] for i in keep]
                if phase == "dev":
                    for i in keep:
                        for t in range(4):
                            expected = refs[key][t][count+i]
                            if expected != [meta[i]["name"], texts[i][t], *targets[i][t], t+1]:
                                raise ValueError(f"replay mismatch {key} {count+i} round {t+1}")
                batch[key] = features[keep], answers, torch.tensor(targets)
            torch.save(batch, dest/path.name)
            count += len(keep)
            if b % 100 == 0:
                print(phase, b, count, round(perf_counter()-before, 1), flush=True)
        if phase == "dev" and any(len(r) != count for v in refs.values() for r in v):
            raise ValueError("incomplete replay")
        print(phase, count, round(perf_counter()-before, 1), flush=True)
        (dest/"count.json").write_text(json.dumps(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "folder", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--evidence-for", type=Path, help="cache input blocks for existing trajectories")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    replay(**vars(parser.parse_args()))
