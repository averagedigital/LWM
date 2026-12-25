"""Measure corrections, regressions and causal selection on frozen video evidence."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from baseline import load
from transfer.matrix import SEEDS
from transfer.motion import questions
from transfer.multimodal import pairs
from transfer.tracking import crops, scene
from vision.data import read


def history(m, x, depth, fixed=False):
    h = m.core.seed.expand(len(x), -1, -1)
    valid = torch.ones_like(h[..., 0], dtype=torch.bool)
    states = []
    for step in range(depth):
        h, _, _ = m.core.advance(x[:, None], h, False, valid)
        weight = m.vote(h).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(1)
        states.append((h*weight[..., None]).sum(1))
        if not fixed and step+1 < depth:
            h, valid, _, _ = m.population(h, valid)
    return torch.stack(states, 1)


def report(pred, truth):
    correct = pred == truth[:, None]
    rows = []
    prev = correct[:, 0]
    for current in correct.T:
        rows.append(dict(accuracy=float(current.float().mean()),
                         pair=float(current.view(2, -1).all(0).float().mean()),
                         fixed=int((current & ~prev).sum()), broken=int((prev & ~current).sum())))
        prev = current
    return rows


def progress(errors):
    return (errors[:, 1:]-errors[:, :-1].detach()).relu().mean()


def select(pred, scores):
    return pred.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)


@torch.no_grad()
def diagnose(m, x, target):
    # Intervene on one transition only, always starting from the native history.
    isolated = deepcopy(m.core)
    isolated.router.weight.zero_()
    isolated.router.bias.zero_()

    def predict(h, valid, votes):
        weights = m.vote(votes).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(1)
        return m.text((h*weights[..., None]).sum(1)).argmax(1)

    h = m.core.seed.expand(len(x), -1, -1)
    valid = torch.ones_like(h[..., 0], dtype=torch.bool)
    h = m.core.advance(x[:, None], h, False, valid)[0]
    prev = predict(h, valid, h)
    counts = dict(broken=0, skip_population=0, skip_links=0, skip_both=0,
                  population_already_wrong=0, lost_in_update=0, saved_by_prior_votes=0)
    for _ in range(7):
        old, mask = h, valid
        start, valid, _, _ = m.population(h, valid)
        h = m.core.advance(x[:, None], start, False, valid)[0]
        current = predict(h, valid, h)
        broken = (prev == target) & (current != target)
        counts["broken"] += int(broken.sum())
        update = broken & (predict(start, valid, start) == target)
        counts["population_already_wrong"] += int((broken & ~update).sum())
        counts["lost_in_update"] += int(update.sum())
        counts["saved_by_prior_votes"] += int((update & (predict(h, valid, start) == target)).sum())
        for key, core, slots, live in (("skip_population", m.core, old, mask),
                                       ("skip_links", isolated, start, valid),
                                       ("skip_both", isolated, old, mask)):
            alt = core.advance(x[:, None], slots, False, live)[0]
            counts[key] += int((broken & (predict(alt, live, alt) == target)).sum())
        prev = current
    return counts


def adapt(original, mode, x, y, seed):
    m = deepcopy(original).requires_grad_(False)
    for module in (m.core, m.population, m.vote):
        module.requires_grad_(True)
    opt = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=.0003)
    rng = torch.Generator().manual_seed(seed)
    schedule = torch.Generator().manual_seed(seed+500)
    for _ in range(160):
        ids = torch.randint(len(x), (64,), generator=rng)
        depth = 1 if mode == "one" else 8
        if mode == "random":
            depth = int(torch.randint(1, 9, (), generator=schedule))
        logits = m.text(history(m, x[ids], depth))
        errors = F.cross_entropy(logits.transpose(1, 2), y[ids, None].expand(-1, depth), reduction="none")
        loss = errors[:, -1].mean() if mode in ("one", "eight", "random") else errors.mean()
        if mode == "progress":
            loss = loss + progress(errors)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite depth loss")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.requires_grad_(False)


def verifier(m, x, y, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(74, 32), nn.GELU(), nn.Linear(32, 1))
    h = torch.cat([history(m, b, 8) for b in x.split(256)])
    z = m.text(h)
    features = torch.cat((h, z), -1).flatten(0, 1)
    target = (z.argmax(-1) == y[:, None]).float().flatten()
    opt = torch.optim.AdamW(net.parameters(), lr=.005)
    for _ in range(200):
        i = torch.randint(len(target), (256,))
        loss = F.binary_cross_entropy_with_logits(net(features[i]).flatten(), target[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def clips(data, x, y, seed, offset):
    rng = torch.Generator().manual_seed(seed+offset)
    a, b = pairs(y, 2, rng)
    direction = torch.randint(2, a.shape, generator=rng)
    indices = torch.where(direction.bool(), torch.stack((b, a)), torch.stack((a, b)))
    video, _, _ = scene(x[indices.T].squeeze(2), "crossing", rng)
    prompts = questions(data/"questions", seed)[int(offset != 0)]
    ask = prompts[torch.arange(len(a)) % len(prompts)].transpose(0, 1).flatten(0, 1)
    return video.repeat(2, 1, 1, 1), ask, y[indices].flatten(), x[indices.flatten()].flatten(1)


def run(data, weights, output):
    output.mkdir(parents=True)
    x, y = read(data/"mnist", "train", 60000)
    test, truth = read(data/"mnist", "t10k", 10000)
    fresh = torch.ones(len(test), dtype=torch.bool)
    for seed in SEEDS:
        a, b = pairs(truth, 2, torch.Generator().manual_seed(seed))
        fresh[torch.cat((a, b))] = False
    for seed in SEEDS:
        base = load(weights, seed).requires_grad_(False)
        train = base.visual(x[:12000].flatten(1))
        v, q, vy, _ = clips(data, x[12000:18000], y[12000:18000], seed, 0)
        validation = base.video(v, q)
        v, q, target, clean = clips(data, test[fresh], truth[fresh], seed, 7301)
        evidence = base.video(v, q)
        for mode in ("native", "fixed", "one", "eight", "uniform", "progress", "random"):
            m = base if mode in ("native", "fixed") else adapt(base, mode, train[:10000], y[:10000], seed)
            h = history(m, evidence, 8, fixed=mode == "fixed")
            z = m.text(h)
            if not torch.isfinite(z).all():
                raise ValueError("nonfinite predictions")
            pred = z.argmax(-1)
            row = dict(seed=seed, mode=mode, rounds=report(pred, target))
            if mode != "fixed":
                check = verifier(m, train[10000:], y[10000:12000], seed)
                scores = check(torch.cat((h, z), -1)).squeeze(-1)
                val = m.text(history(m, validation, 8)).argmax(-1)
                validation_rows = report(val, vy)
                best = max(range(8), key=lambda k: validation_rows[k]["pair"])
                row["validation_depth"] = best+1
                row["selected"] = row["rounds"][best]
                for key, rank in (("verified", scores), ("confidence", z.softmax(-1).amax(-1))):
                    row[key] = report(select(pred, rank)[:, None], target)[0]
                row["oracle"] = float((pred == target[:, None]).any(1).float().mean())
            if mode == "native":
                torch.testing.assert_close(h[:, 1], m(evidence)[0])
                native = pred
                row["causes"] = diagnose(m, evidence, target)
                # Direction order is known to the evaluator only.
                tracks = crops(v, m.tracker(v))
                chosen = tracks[torch.arange(len(v)), torch.arange(2).repeat_interleave(len(v)//2)]
                for key, pixels in (("perfect_selection", chosen), ("clean", clean)):
                    alt = m.text(m(m.visual(pixels))[0]).argmax(1)
                    row[key] = report(alt[:, None], target)[0]
            if mode == "fixed":
                broken = (native[:, 0] == target) & (native[:, 1] != target)
                row["rescued_without_population"] = int((broken & (pred[:, 1] == target)).sum())
            (output/f"{seed}-{mode}.json").write_text(json.dumps(row, allow_nan=False))
            print(seed, mode, [round(r["pair"]*100, 1) for r in row["rounds"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.data, args.weights, args.output)
