"""Revisit separate speech, order, track and color evidence on moving digit clips."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from baseline import load
from core.adaptive import Transition
from transfer.matrix import SEEDS
from transfer.motion import clip, questions
from vision.data import read

COLORS = ("red", "green", "blue", "yellow")
RGB = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 0.]])


def encode_order(words):
    return torch.tensor([("first", "last").index(w) for w in words])


def draw(images, direction, colors, rng):
    n = len(images)
    video = clip(images, direction)[..., None].expand(-1, -1, -1, -1, 3).clone()
    # Colored pixels sit at the two possible center crossings on each side.
    x = torch.tensor([24, 34, 24, 34]) + 2*torch.randint(2, (n, 4), generator=rng)
    y = torch.tensor([14, 14, 42, 42])
    video[torch.arange(n)[:, None], :, y, x] = RGB[colors][:, :, None]
    side = torch.tensor([1, 0, 0, 1])
    lane = direction[:, None] ^ torch.tensor([0, 0, 1, 1])
    return video, colors.gather(1, 2*lane+side)


def markers(video):
    frame = video[:, 0]
    masks = (frame[:, :, :, None] == RGB).all(-1).float()
    if not (masks.sum((1, 2)) == 1).all():
        raise ValueError("expected one marker per color")
    x = (masks.sum(1)*torch.arange(60)[:, None]).sum(1)
    y = (masks.sum(2)*torch.arange(56)[:, None]).sum(1)
    return torch.cat((((x-30)/5)[..., None], ((y-28)/14)[..., None],
                      torch.eye(4).expand(len(video), -1, -1)), -1)


@torch.no_grad()
def dataset(m, images, voices, n, seed):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(images), generator=rng)[:2*n].view(n, 2)
    direction = torch.randint(2, (n,), generator=rng)
    colors = torch.rand(n, 4, generator=rng).argsort(1)
    tracks, marks, labels = [], [], []
    for i in range(0, n, 32):
        rows = slice(i, i+32)
        video, truth = draw(images[ids[rows]].squeeze(2), direction[rows], colors[rows], rng)
        xy = m.tracker(video.amin(-1))
        x = xy[..., 0]
        key = m.track((x-x.mean(-1, keepdim=True))/8)
        tracks.append(torch.cat((key, (x[:, :, -1:]-x[:, :, :1])/16,
                                 (xy[..., 1].mean(-1, keepdim=True)-14)/14), -1))
        marks.append(markers(video))
        labels.append(truth)
    voice = voices[torch.arange(n) % len(voices)]
    q = m.question(voice).repeat_interleave(2, dim=1).flatten(0, 1)
    order = encode_order(["first", "last"]*2*n)
    return (q, order, torch.cat(tracks).repeat_interleave(4, 0),
            torch.cat(marks).repeat_interleave(4, 0), torch.cat(labels).flatten())


def relax(delta, state, step):
    # TAPS (Adam), with a single warm-up update and per-example statistics.
    beta = .8
    mean, energy = (0., 0.) if state is None else state
    mean = beta*mean + (1-beta)*delta
    energy = beta*energy + (1-beta)*delta.square().mean(-1, keepdim=True)
    correction = 1-beta**step
    persistent = (mean/correction).square().mean(-1, keepdim=True)
    fluctuation = (energy/correction-persistent).clamp_min(0)
    balance = (persistent-1.5*fluctuation)/(persistent+1.5*fluctuation+1e-8)
    scale = (1+.275*balance).clamp(.8, 1.2)
    return (delta if step == 1 else scale*delta), (mean, energy)


class Binder(nn.Module):
    def __init__(self, kind, memory=False):
        super().__init__()
        self.kind = kind
        self.order = nn.Embedding(2, 8)
        self.revisit = nn.Linear(32, 8, bias=False)
        self.address = nn.Sequential(nn.Linear(58, 32), nn.GELU(), nn.Linear(32, 2))
        self.embed = nn.Linear(32, 32)
        self.head = nn.Linear(32, 4)
        if kind == "gru":
            self.block = nn.GRUCell(32, 32)
        elif kind == "mlp":
            self.block = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32), nn.LayerNorm(32))
        elif kind == "transition":
            self.block = Transition(32, 1)
            with torch.no_grad():
                self.block.activate.bias[1] += 1
        else:
            raise ValueError(kind)
        self.memory = memory
        if memory:
            self.score = nn.Linear(32, 1, bias=False)
            self.decay = nn.Parameter(torch.zeros(()))

    def forward(self, q, order, tracks, marks, depth, *, fixed=False, taps=False, reveal=1):
        if depth < 1:
            raise ValueError("positive depth required")
        query = torch.cat((q, self.order(order)), -1)
        h = self.block.seed.expand(len(q), -1) if self.kind == "transition" else q.new_zeros(len(q), 32)
        logits, attention = [], []
        state = mass = None
        for step in range(1, depth+1):
            if step == 1 or fixed not in (True, "track"):
                a = ((q+self.revisit(h))[:, None]*tracks[:, :, :8]).sum(-1).softmax(-1)
                track = (tracks*a[..., None]).sum(1)
            if step == 1 or fixed not in (True, "marker"):
                key = self.address(torch.cat((query, track, h), -1))
                b = (key[:, None]*marks[:, :, :2]).sum(-1).softmax(-1)
            marker = (marks*b[..., None]).sum(1)
            if step < reveal:
                marker = torch.cat((marker[:, :2], torch.zeros_like(marker[:, 2:])), -1)
            evidence = self.embed(torch.cat((query, track, marker), -1))
            attention.append(torch.stack((F.pad(a, (0, 2)), b), 1))
            if self.kind == "transition":
                candidate = self.block.advance(evidence[:, None], h[:, None], False)[0][:, 0]
            elif self.kind == "mlp":
                candidate = self.block(torch.cat((evidence, h), -1))
            else:
                candidate = self.block(evidence, h)
            if taps:
                delta, state = relax(candidate-h, state, step)
                candidate = h+delta
            if self.memory:
                score = self.score(F.normalize(candidate, dim=-1)*32**.5)
                if mass is not None:
                    mass = torch.logaddexp(mass-F.softplus(self.decay), score)
                    candidate = h+(score-mass).exp()*(candidate-h)
                else:
                    mass = score
            h = candidate
            logits.append(self.head(h))
        return torch.stack(logits, 1), torch.stack(attention, 1)


def scores(pred, truth):
    correct = pred == truth[:, None]
    return (correct.float().mean(0).tolist(),
            correct.view(-1, 4, pred.size(1)).all(1).float().mean(0).tolist())


class Fused(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(54, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, q, order, tracks, marks, depth):
        x = torch.cat((q, F.one_hot(order, 2), tracks.flatten(1), marks.flatten(1)), -1)
        return self.net(x)[:, None], None


@torch.no_grad()
def evaluate(model, batch, depth, **options):
    q, order, tracks, marks, truth = batch
    logits, att = model(*batch[:-1], depth, **options)
    pred = logits.argmax(-1)
    acc, exact = scores(pred, truth)
    row = dict(accuracy=acc, exact=exact, parameters=sum(p.numel() for p in model.parameters()))
    if depth >= 4:
        shift = att[:, 0].argmax(-1) != att[:, 3].argmax(-1)
        row["shift"] = shift.float().mean(0).tolist()
        first, fourth = pred[:, 0] == truth, pred[:, 3] == truth
        row["repairs"] = int((~first & fourth).sum())
        row["breaks"] = int((first & ~fourth).sum())
    shifted = marks.clone()
    shifted[:, :, :2] = marks[:, :, :2].roll(1, 1)
    other_voice = q.view(-1, 4, 8).roll(2, 1).flatten(0, 1)
    for name, voice, word, visual, target in (
        ("speech", other_voice, order, marks, truth.view(-1, 4).roll(2, 1).flatten()),
        ("text", q, 1-order, marks, truth.view(-1, 2).flip(1).flatten()),
        ("palette", q, order, shifted, (truth+1)%4),
    ):
        z, _ = model(voice, word, tracks, visual, min(depth, 4), **options)
        choice = z[:, -1].argmax(-1)
        row[name] = [(choice == t).float().mean().item() for t in (truth, target)]
    return row


def run(output):
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    data = Path("runs/multimodal")
    train = read(data/"mnist", "train", 60000)[0]
    test = read(data/"mnist", "t10k", 10000)[0]
    for seed in SEEDS:
        m = load(Path("baseline/weights"), seed).eval().requires_grad_(False)
        seen, held = questions(data/"questions", seed)
        fit = dataset(m, train, seen, 768, seed)
        check = dataset(m, test, held, 240, seed+1000)
        batches = torch.randint(len(fit[-1]), (400, 64), generator=torch.Generator().manual_seed(seed+500))
        for mode in ("fused", "one", "fixed", "mlp", "gru", "memory", "transition", "mlp_fixed", "transition_fixed"):
            torch.manual_seed(seed)
            kind = mode.removesuffix("_fixed") if mode.startswith(("transition", "mlp")) else "gru"
            model = Fused() if mode == "fused" else Binder(kind, mode == "memory")
            depth = 1 if mode in ("one", "fused") else 4
            options = {"fixed": True} if mode.endswith("fixed") else {}
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            for idx in batches:
                z, _ = model(*(x[idx] for x in fit[:-1]), depth, **options)
                loss = F.cross_entropy(z[:, -1], fit[-1][idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            model.eval()
            torch.save(model.state_dict(), output/f"{seed}-{mode}.pt")
            variants = {mode: options}
            if mode == "gru":
                variants.update(freeze=dict(fixed=True), hidden=dict(reveal=9), reveal=dict(reveal=2),
                                lock_track=dict(fixed="track"), lock_marker=dict(fixed="marker"))
            if mode in ("gru", "memory"):
                variants[mode+"_taps"] = dict(taps=True)
            for name, flags in variants.items():
                row = evaluate(model, check, 8 if depth == 4 else 1, **flags)
                (output/f"{seed}-{name}.json").write_text(json.dumps(row, indent=2))
                print(seed, name, [round(x*100, 1) for x in row["exact"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
