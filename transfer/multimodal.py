"""Held-out readouts for ordered MNIST pairs and spoken digits."""
import argparse
import json
from pathlib import Path
import wave

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from core.dynamic import Population
from transfer.matrix import SEEDS, group_split, recordings
from vision.data import read

WORDS = "zero one two three four five six seven eight nine".split()


def spectrum(signal):
    return torch.stft(signal, 128, 64, window=torch.hann_window(128),
                      return_complex=True).abs().log1p()


def synthesize(spec):
    magnitude = spec.clamp(0, 5).expm1()
    window = torch.hann_window(128)
    phase = torch.ones_like(magnitude, dtype=torch.complex64)
    for _ in range(16):
        signal = torch.istft(magnitude*phase, 128, 64, window=window, length=4096)
        z = torch.stft(signal, 128, 64, window=window, return_complex=True)
        phase = z/z.abs().clamp_min(1e-8)
    return signal/signal.abs().amax(1, keepdim=True).clamp_min(1e-8)


def speech(path):
    clips, digits, speakers = [], [], []
    for x, digit, speaker in recordings(path):
        clips.append(F.pad(x[:4096], (0, max(0, 4096-len(x)))))
        digits.append(digit)
        speakers.append(speaker)
    if len(clips) != 3000 or any(speakers.count(s) != 500 for s in set(speakers)):
        raise ValueError("expected six speakers with 500 clips each")
    x = torch.stack(clips)
    return spectrum(x/x.abs().amax(1, keepdim=True).clamp_min(1)), torch.tensor(digits), speakers


def groups(y):
    return [torch.where(y == i)[0] for i in range(10)]


def sample(groups, labels, rng):
    return torch.stack([g[torch.randint(len(g), labels.shape, generator=rng)]
                        for g in groups]).gather(0, labels[None]).squeeze(0)


def pairs(y, repeats, rng):
    a, b = torch.where(~torch.eye(10, dtype=torch.bool))
    return sample(groups(y), a.repeat(repeats), rng), sample(groups(y), b.repeat(repeats), rng)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(10, 64)
        self.visual = nn.Sequential(nn.Linear(784, 128), nn.GELU(), nn.Linear(128, 64))
        self.sound = nn.Sequential(nn.Linear(33*33, 128), nn.GELU(), nn.Linear(128, 64))
        self.question = nn.Embedding(2, 128)
        self.core = Transition(64, 4)
        self.population = Population(64, 16)
        self.vote = nn.Linear(64, 1)
        self.text = nn.Linear(64, 10)
        self.image = nn.Linear(64, 784)
        self.audio = nn.Linear(64, 65*65)

    def listen(self, spec):
        return self.sound(F.avg_pool2d(spec[:, None], 2, ceil_mode=True).flatten(1))

    def video(self, frames, question):
        features = self.visual(frames)
        return (features*self.question(question).view(-1, 2, 64)).sum(1)

    def forward(self, evidence):
        h = self.core.seed.expand(len(evidence), -1, -1)
        h, first, _ = self.core.advance(evidence[:, None], h, False)
        h, valid, _, _ = self.population(h, torch.ones_like(first, dtype=torch.bool))
        h, second, _ = self.core.advance(evidence[:, None], h, False, valid)
        weights = self.vote(h).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(1)
        return (h*weights[..., None]).sum(1), ~(first.bool().any(1) | second.bool().any(1))


def loss(model, h, y, images, sounds, align):
    word, image, audio, _ = h
    total = F.cross_entropy(model.text(h.flatten(0, 1)), y.repeat(4))
    total = total + F.mse_loss(model.image(torch.cat((word, image))), images.repeat(2, 1))
    total = total + F.mse_loss(model.audio(torch.cat((word, audio))), sounds.repeat(2, 1))
    if align:
        total = total + (1-F.cosine_similarity(h[1:], word.detach(), dim=-1)).mean()
    return total


def batches(images, labels, sounds, digits, seed):
    rng = torch.Generator().manual_seed(seed)
    pictures, utterances = groups(labels), groups(digits)
    for _ in range(400):
        y = torch.randint(10, (32,), generator=rng)
        other = (y+torch.randint(1, 10, y.shape, generator=rng)) % 10
        q = torch.randint(2, y.shape, generator=rng)
        frames = torch.stack((y, other), 1)
        frames = torch.where(q[:, None].bool(), frames.flip(1), frames)
        video = images[sample(pictures, frames, rng)]
        x = images[sample(pictures, y, rng)]
        ids = sample(utterances, y, rng)
        yield y, x, sounds[ids], video, q, ids


def train(images, labels, sounds, digits, seed, align):
    torch.manual_seed(seed)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for y, x, s, video, q, _ in batches(images, labels, sounds, digits, seed):
        evidence = torch.cat((model.word(y), model.visual(x), model.listen(s), model.video(video, q)))
        h, _ = model(evidence)
        error = loss(model, h.view(4, len(y), 64), y, x, s.flatten(1), align)
        if not torch.isfinite(error):
            raise ValueError("nonfinite training loss")
        optimizer.zero_grad()
        error.backward()
        optimizer.step()
    return model.eval()


def judge(x, y, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(5),
                        nn.Flatten(), nn.Linear(800, 10))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    for _ in range(400):
        i = torch.randint(len(x), (64,))
        error = F.cross_entropy(net(x[i]), y[i])
        optimizer.zero_grad()
        error.backward()
        optimizer.step()
    return net.eval()


def accuracy(pred, y):
    return float((pred == y).float().mean())


def via_word_pair(predicted, truth, decoded_words):
    return float((decoded_words[predicted] == truth).view(2, -1).all(0).float().mean())


@torch.inference_mode()
def evaluate(m, visual, acoustic, x, y, s, d, seed, folder):
    rng = torch.Generator().manual_seed(seed)
    a, b = pairs(y, 2, rng)
    frames = x[torch.stack((a, b), 1)]
    q = torch.arange(2).repeat_interleave(len(a))
    inputs = {
        "word": (m.word(torch.arange(10)), torch.arange(10)),
        "picture": (m.visual(x), y),
        "sound": (m.listen(s), d),
        "video": (m.video(frames.repeat(2, 1, 1), q), torch.cat((y[a], y[b]))),
    }
    words, _ = m(inputs["word"][0])
    spoken = synthesize(m.audio(words).view(-1, 65, 65))
    decoded_words = acoustic(spectrum(spoken)[:, None]).argmax(1)
    result = {}
    for name, (evidence, truth) in inputs.items():
        h, idle = m(evidence)
        text = m.text(h).argmax(1)
        images = m.image(h).view(-1, 1, 28, 28).clamp(0, 1)
        picture = visual(images).argmax(1)
        waves = torch.cat([synthesize(m.audio(chunk).view(-1, 65, 65))
                           for chunk in h.split(128)])
        audio = acoustic(spectrum(waves)[:, None]).argmax(1)
        row = {"idle": float(idle.float().mean())}
        for key, pred in (("text", text), ("image", picture), ("audio", audio)):
            row[key] = accuracy(pred, truth)
            if name == "video":
                row[key+"_pair"] = float((pred == truth).view(2, -1).all(0).float().mean())
        if name == "video":
            row["via_word_pair"] = via_word_pair(text, truth, decoded_words)
            rev, _ = m(m.video(frames.flip(1), q[:len(a)]))
            row["reverse_text"] = accuracy(m.text(rev).argmax(1), y[b])
            row["all_correct"] = float(((audio == truth) & (picture == truth)
                                        & (text == truth)).float().mean())
            for i, question in ((0, "first"), (len(a), "last")):
                with wave.open(str(folder/f"{question}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 8000, 0, "NONE", ""))
                    wav.writeframes(bytes((waves[i]*32767).short().view(torch.uint8).tolist()))
                row[question] = dict(expected=int(truth[i]), text=WORDS[text[i]], audio=int(audio[i]))
            torch.save(dict(frames=frames[0].clone(), images=images[::len(a)].clone()), folder/"example.pt")
        result[name] = row
    return result


def run(data, output):
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    x, y = read(data/"mnist", "train", 60000)
    test, truth = read(data/"mnist", "t10k", 10000)
    s, d, speakers = speech(data/"digits.zip")
    for seed in SEEDS:
        train_ids, held = group_split(speakers, seed)
        visual = judge(x, y, seed)
        acoustic = judge(s[train_ids, None], d[train_ids], seed)
        with torch.no_grad():
            calibration = dict(image=accuracy(visual(test).argmax(1), truth),
                               audio=accuracy(acoustic(s[held, None]).argmax(1), d[held]))
        subset = sample(groups(truth), torch.arange(10).repeat(100),
                        torch.Generator().manual_seed(seed))
        for align in (False, True):
            folder = output/f"{seed}-{'aligned' if align else 'baseline'}"
            folder.mkdir()
            model = train(x.flatten(1), y, s[train_ids], d[train_ids], seed, align)
            scores = evaluate(model, visual, acoustic, test[subset].flatten(1), truth[subset],
                              s[held], d[held], seed, folder)
            row = dict(seed=seed, align=align, calibration=calibration, **scores)
            torch.save(model.state_dict(), folder/"model.pt")
            (folder/"scores.json").write_text(json.dumps(row, indent=2, allow_nan=False))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
