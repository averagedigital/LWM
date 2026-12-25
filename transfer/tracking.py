"""Learn two direction-indexed tracks from pixels in a nine-frame clip."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from transfer.matrix import SEEDS
from transfer.motion import Motion, clip, measure, questions
from transfer.ablation import speaker_split
from transfer.multimodal import judge, pairs, speech
from vision.data import read

SCENES = ("lanes", "crossing", "occluded")


def scene(images, kind, rng):
    n = len(images)
    t = torch.arange(-4, 5)
    sign = torch.tensor([-1, 1])[:, None]
    hidden = torch.zeros(n, 2, 9, dtype=torch.bool)
    if kind == "lanes":
        direction = torch.randint(2, (n,), generator=rng)
        x = (16 + 2*sign*t).expand(n, -1, -1)
        y = (28*(direction[:, None] ^ torch.arange(2)))[:, :, None].expand_as(x)
        frames = clip(torch.where(direction[:, None, None, None].bool(), images.flip(1), images), direction)
        return frames, torch.stack((x, y), -1), hidden
    if kind not in ("crossing", "occluded", "shifted"):
        raise ValueError(kind)
    center = torch.randint(12, 21, (n, 1, 1), generator=rng)
    speed = torch.randint(2, 4, (n, 2, 1), generator=rng)
    if kind == "shifted":
        t = t + 2*torch.randint(2, (n, 1, 1), generator=rng)-1
        center = center.clamp(15, 17)
    x = center + speed*sign*t
    height = torch.randint(8, 21, (n, 1, 1), generator=rng)
    slope = torch.randint(-2, 3, (n, 2, 1), generator=rng)
    if kind == "shifted":
        height = height.clamp(10, 18)
    y = height + slope*t
    if kind == "occluded":
        start = torch.randint(1, 6, (n, 1), generator=rng)
        which = torch.randint(2, (n,), generator=rng)
        hidden[torch.arange(n), which] = (t+4 >= start) & (t+4 < start+3)
    index = (y[..., None, None]+torch.arange(28)[:, None])*60 + x[..., None, None]+torch.arange(28)
    pixels = images[:, :, None]*~hidden[..., None, None]
    layers = images.new_zeros(n, 2, 9, 56*60)
    layers.scatter_(-1, index.flatten(3), pixels.flatten(3))
    return layers.amax(1).view(n, 9, 56, 60), torch.stack((x, y), -1), hidden


class Tracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.maps = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(9, 24, 5, 2, 2), nn.GELU(),
                                  nn.Conv2d(24, 32, 5, padding=2), nn.GELU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 18, 1))
        grid = torch.cartesian_prod(torch.arange(14), torch.arange(15)).flip(1)
        self.register_buffer("locations", grid.float()*4-12)

    def forward(self, frames):
        prob = self.maps(frames).flatten(2).softmax(-1)
        return (prob @ self.locations).view(-1, 2, 9, 2)


def crops(frames, xy):
    x, y = xy.round().long().unbind(-1)
    index = ((y.clamp(0, 28)[..., None, None]+torch.arange(28)[:, None])*60
             + x.clamp(0, 32)[..., None, None]+torch.arange(28))
    aligned = frames.flatten(2)[:, None].expand(-1, 2, -1, -1).gather(-1, index.flatten(3))
    return aligned.median(2).values


def train(data, output):
    output.mkdir(parents=True)
    images, y = read(data/"mnist", "train", 60000)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Tracker()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        rng = torch.Generator().manual_seed(seed)
        for step in range(900):
            ids = torch.randint(len(y), (32, 2), generator=rng)
            frames, xy, _ = scene(images[ids].squeeze(2), SCENES[step % 3], rng)
            error = (model(frames)-xy).square().mean()
            if not torch.isfinite(error):
                raise ValueError("nonfinite tracking loss")
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
            if step % 300 == 299:
                print(seed, step+1, float(error.detach()), flush=True)
        torch.save(model.state_dict(), output/f"tracker-{seed}.pt")


class Tracked(Motion):
    def __init__(self):
        super().__init__()
        self.tracker = Tracker()

    @classmethod
    def restore(cls, reference, output, seed):
        weights = torch.load(reference/f"{seed}-contrastive.pt", map_location="cpu", weights_only=True)
        tracking = torch.load(output/f"tracker-{seed}.pt", map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict({**weights, **{f"tracker.{k}": v for k, v in tracking.items()}})
        return model.eval()

    def video(self, frames, question):
        xy = self.tracker(frames)
        x = xy[..., 0]
        tracks = (x-x.mean(-1, keepdim=True))/8
        logits = (self.track(tracks)*self.question(question)[:, None]).sum(-1)
        appearance = self.visual(crops(frames, xy))
        return (appearance*logits.softmax(1)[..., None]).sum(1)


@torch.inference_mode()
def rounds(model, frames, prompts, truth):
    evidence = model.video(frames.repeat(2, 1, 1, 1), prompts)
    slots = model.core.seed.expand(len(evidence), -1, -1)
    h, _, _ = model.core.advance(evidence[:, None], slots, False)
    first = model.text((model.vote(h).softmax(1)*h).sum(1)).argmax(1) == truth
    final, _ = model(evidence)
    second = model.text(final).argmax(1) == truth
    return dict(first=int(first.sum()), second=int(second.sum()), n=len(truth),
                fixed=int((~first & second).sum()), regressed=int((first & ~second).sum()))


@torch.inference_mode()
def compare(data, reference, output, seed, judges):
    images, y = read(data/"mnist", "t10k", 10000)
    _, prompts = questions(data/"questions", seed)
    rng = torch.Generator().manual_seed(seed)
    a, b = pairs(y, 2, rng)
    lane_state = rng.get_state()
    direction = torch.randint(2, a.shape, generator=rng)
    indices = torch.where(direction.bool(), torch.stack((b, a)), torch.stack((a, b)))
    truth = y[indices].flatten()
    digits = images[indices.T].squeeze(2)
    ask = prompts[torch.arange(len(a)) % len(prompts)].transpose(0, 1).flatten(0, 1)
    base = Motion()
    base.load_state_dict(torch.load(reference/f"{seed}-contrastive.pt", weights_only=True))
    candidate = Tracked.restore(reference, output, seed)
    for kind in (*SCENES, "shifted"):
        generator = torch.Generator().manual_seed(seed+500)
        if kind == "lanes":
            generator.set_state(lane_state)
        frames, xy, hidden = scene(digits, kind, generator)
        for mode, model in (("reference", base), ("tracked", candidate)):
            folder = output/f"{seed}-{kind}-{mode}"
            row = measure(model.eval(), frames, ask, truth, *judges, folder)
            row["rounds"] = rounds(model, frames, ask, truth)
            if mode == "tracked":
                hit = (candidate.tracker(frames)-xy).norm(dim=-1) <= 4
                row["localized"] = float(hit.float().mean())
                if hidden.any():
                    row["hidden"] = float(hit[hidden].float().mean())
            row.update(seed=seed, scene=kind, mode=mode)
            (folder/"scores.json").write_text(json.dumps(row, indent=2, allow_nan=False))
            print(seed, kind, mode, row["joint_pair"], row["text"], flush=True)


def evaluate(data, reference, output):
    images, labels = read(data/"mnist", "train", 60000)
    sounds, digits, speakers = speech(data/"digits.zip")
    for seed in SEEDS:
        ids, _, voices = speaker_split(speakers, seed)
        real = sounds[ids, None]
        split = torch.arange(len(ids)) % 5 == 0
        judges = (judge(images, labels, seed), judge(real, digits[ids], seed),
                  judge(real[~split], voices[~split], seed))
        compare(data, reference, output, seed, judges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.data, args.output)
    evaluate(args.data, args.reference, args.output)
