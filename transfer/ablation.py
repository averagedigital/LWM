"""Paired controls for alignment, speaker conditioning and recurrent computation."""
import argparse
import json
from pathlib import Path
import wave

import torch
from torch import nn
from torch.nn import functional as F

from transfer.matrix import SEEDS, group_split
from transfer.multimodal import (Model, accuracy, batches, groups, judge, loss, pairs,
                                 sample, spectrum, speech, synthesize)
from vision.data import read

MODES = ("anchor", "symmetric", "nonverbal", "voice", "mlp", "contrastive")
WITHOUT_WORDS = ("nonverbal", "contrastive")


class FeedForward(Model):
    def __init__(self):
        super().__init__()
        del self.core, self.population, self.vote
        self.net = nn.Sequential(nn.Linear(64, 458), nn.GELU(), nn.Linear(458, 64))

    def forward(self, evidence):
        return self.net(evidence), None


def build(mode, seed):
    if mode not in MODES:
        raise ValueError(mode)
    torch.manual_seed(seed)
    m = FeedForward() if mode == "mlp" else Model()
    if mode == "voice":
        m.style = nn.Embedding(4, 128)
        nn.init.zeros_(m.style.weight)
    return m


def symmetric(h):
    left, right = torch.triu_indices(len(h), len(h), offset=1)
    return (1-F.cosine_similarity(h[left], h[right], dim=-1)).mean()


def contrastive(h, y):
    z = F.normalize(h, dim=-1)
    left, right = torch.where(~torch.eye(len(h), dtype=torch.bool))
    scores = z[left] @ z[right].transpose(1, 2) / .1
    same = (y[:, None] == y).float()
    return -(scores.log_softmax(-1)*same).sum(-1).div(same.sum(-1)).mean()


def render(m, h, speaker):
    scale, bias = m.style(speaker).chunk(2, -1)
    return m.audio(h*(1+scale)+bias)


def objective(m, batch, mode):
    y, x, s, video, q, speaker = batch
    evidence = [m.visual(x), m.listen(s), m.video(video, q)]
    if mode not in WITHOUT_WORDS:
        evidence.insert(0, m.word(y))
    h, _ = m(torch.cat(evidence))
    h = h.view(len(evidence), len(y), 64)
    target = s.flatten(1)
    if mode in WITHOUT_WORDS:
        total = symmetric(h) + F.mse_loss(m.image(h[0]), x) + F.mse_loss(m.audio(h[1]), target)
        return total + contrastive(h, y) if mode == "contrastive" else total
    if mode == "voice":
        audio = render(m, torch.cat((h[0], h[2])), speaker.repeat(2))
        total = F.cross_entropy(m.text(h.flatten(0, 1)), y.repeat(4))
        total = total + F.mse_loss(m.image(torch.cat((h[0], h[1]))), x.repeat(2, 1))
        return total + F.mse_loss(audio, target.repeat(2, 1)) + symmetric(h)
    total = loss(m, h, y, x, target, mode == "anchor")
    return total if mode == "anchor" else total + symmetric(h)


def speaker_split(speakers, seed):
    ids, held = group_split(speakers, seed)
    names = sorted({speakers[i] for i in ids})
    return ids, held, torch.tensor([names.index(speakers[i]) for i in ids])


def train(data, output):
    output.mkdir(parents=True)
    x, y = read(data/"mnist", "train", 60000)
    s, d, speakers = speech(data/"digits.zip")
    for seed in SEEDS:
        ids, _, voices = speaker_split(speakers, seed)
        for mode in MODES:
            m = build(mode, seed)
            optimizer = torch.optim.AdamW(m.parameters(), lr=.002)
            for batch in batches(x.flatten(1), y, s[ids], d[ids], seed):
                error = objective(m, (*batch[:-1], voices[batch[-1]]), mode)
                if not torch.isfinite(error):
                    raise ValueError("nonfinite training loss")
                optimizer.zero_grad()
                error.backward()
                optimizer.step()
            torch.save(m.state_dict(), output/f"{seed}-{mode}.pt")
            print(seed, mode, float(error.detach()), flush=True)


def voice_scores(digits, identities, truth):
    correct = digits == truth
    identified = identities == torch.arange(len(digits))[:, None]
    return dict(audio=float(correct.float().mean()),
                audio_pair=float(correct.view(len(digits), 2, -1).all(1).float().mean()),
                speaker=float(identified.float().mean()),
                joint=float((identified & correct).float().mean()),
                all_voices=float(correct.all(0).float().mean()))


@torch.inference_mode()
def measure(m, mode, frames, truth, visual, acoustic, identity, folder):
    q = torch.arange(2).repeat_interleave(len(frames))
    h, idle = m(m.video(frames.repeat(2, 1, 1), q))
    result = {}
    if idle is not None:
        result["idle"] = float(idle.float().mean())
    if mode not in WITHOUT_WORDS:
        text = m.text(h).argmax(1)
        result["text_pair"] = float((text == truth).view(2, -1).all(0).float().mean())
    image = visual(m.image(h).view(-1, 1, 28, 28).clamp(0, 1)).argmax(1)
    result["image_pair"] = float((image == truth).view(2, -1).all(0).float().mean())
    digits, identities = [], []
    for i in range(4 if mode == "voice" else 1):
        output = render(m, h, torch.full_like(truth, i)) if mode == "voice" else m.audio(h)
        waves = torch.cat([synthesize(chunk.view(-1, 65, 65)) for chunk in output.split(128)])
        features = spectrum(waves)[:, None]
        digits.append(acoustic(features).argmax(1))
        if mode == "voice":
            identities.append(identity(features).argmax(1))
            with wave.open(str(folder/f"voice-{i}.wav"), "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", ""))
                wav.writeframes(bytes((waves[0]*32767).short().view(torch.uint8).tolist()))
    if mode == "voice":
        result.update(voice_scores(torch.stack(digits), torch.stack(identities), truth))
    else:
        result["audio"] = accuracy(digits[0], truth)
        result["audio_pair"] = float((digits[0] == truth).view(2, -1).all(0).float().mean())
    return result


def evaluate(data, output):
    x, y = read(data/"mnist", "train", 60000)
    test, labels = read(data/"mnist", "t10k", 10000)
    s, d, speakers = speech(data/"digits.zip")
    for seed in SEEDS:
        folder = output/str(seed)
        folder.mkdir()
        ids, held, voices = speaker_split(speakers, seed)
        visual = judge(x, y, seed)
        acoustic = judge(s[ids, None], d[ids], seed)
        # Hold out every fifth recording within each speaker and digit.
        split = torch.arange(len(ids)) % 5 == 0
        real = s[ids, None]
        identity = judge(real[~split], voices[~split], seed)
        with torch.no_grad():
            calibration = dict(speaker=accuracy(identity(real[split]).argmax(1), voices[split]),
                               audio=accuracy(acoustic(s[held, None]).argmax(1), d[held]))
        subset = sample(groups(labels), torch.arange(10).repeat(100),
                        torch.Generator().manual_seed(seed))
        a, b = pairs(labels[subset], 2, torch.Generator().manual_seed(seed))
        frames = test[subset][torch.stack((a, b), 1)].flatten(2)
        truth = torch.cat((labels[subset][a], labels[subset][b]))
        for mode in MODES:
            m = build(mode, seed)
            m.load_state_dict(torch.load(output/f"{seed}-{mode}.pt", weights_only=True))
            scores = measure(m.eval(), mode, frames, truth, visual, acoustic, identity, folder)
            row = dict(seed=seed, mode=mode, calibration=calibration, **scores)
            (folder/f"{mode}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.data, args.output)
    evaluate(args.data, args.output)
