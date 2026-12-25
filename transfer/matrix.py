"""Paired frozen-core transfer across four classification domains."""
import argparse
import io
import json
from pathlib import Path
import wave
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from core.dynamic import Population
from tabular.regression import standardize
from vision.data import read
from vision.segmentation.model import Pets

SEEDS = (17, 29, 41)
DOMAINS = ("wine", "fashion", "audio", "text")


def group_split(speakers, seed):
    groups = sorted(set(speakers))
    if len(groups) != 6:
        raise ValueError("expected six speakers")
    start = SEEDS.index(seed)*2
    held = set(groups[start:start+2])
    return ([i for i, s in enumerate(speakers) if s not in held],
            [i for i, s in enumerate(speakers) if s in held])


def reviews(lines):
    result = {}
    for line in lines:
        text, label = line.rsplit("\t", 1)
        key = " ".join(text.lower().split())
        y = int(label)
        if not key or y not in (0, 1) or result.setdefault(key, y) != y:
            raise ValueError("invalid or conflicting review")
    return result


def recordings(path):
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".wav"):
                continue
            digit, speaker, _ = Path(name).stem.split("_")
            with wave.open(io.BytesIO(archive.read(name))) as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (8000, 1, 2):
                    raise ValueError("expected mono 8 kHz PCM16")
                data = bytearray(wav.readframes(wav.getnframes()))
            signal = torch.frombuffer(data, dtype=torch.int16).float()
            yield signal, int(digit), speaker


def audio_data(path):
    features, speakers, labels = [], [], []
    window = torch.hann_window(256)
    for signal, digit, speaker in recordings(path):
        signal = signal/signal.abs().max().clamp_min(1)
        spec = torch.stft(signal, 256, 80, window=window, return_complex=True)
        features.append(F.adaptive_avg_pool2d(spec.abs().log1p()[None], (32, 32)))
        speakers.append(speaker)
        labels.append(digit)
    if len(features) != 3000:
        raise ValueError("expected 3000 clips")
    return torch.stack(features), torch.tensor(labels), speakers


def dataset(name, seed, folder):
    from sklearn import datasets
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer

    if name == "fashion":
        x, y = read(folder/"data", "train", 60000)
        test, truth = read(folder/"data", "t10k", 10000)
        return x, y, test, truth
    if name == "audio":
        x, y, speakers = audio_data(folder/"matrix_data/digits.zip")
        a, b = group_split(speakers, seed)
        return x[a], y[a], x[b], y[b]
    if name == "text":
        with ZipFile(folder/"matrix_data/text.zip") as archive:
            rows = reviews(line for file in sorted(archive.namelist())
                           if file.startswith("sentiment ") and file.endswith("_labelled.txt")
                           for line in archive.read(file).decode().split("\n") if line.strip())
        if len(rows) != 2979:
            raise ValueError("unexpected review corpus")
        x, y = list(rows), list(rows.values())
    elif name == "diabetes":
        x, y = datasets.load_diabetes(return_X_y=True, scaled=False)
    else:
        loader = {"wine": datasets.load_wine, "iris": datasets.load_iris,
                  "cancer": datasets.load_breast_cancer}[name]
        x, y = loader(return_X_y=True)
    a, b, train, test = train_test_split(x, y, test_size=.2, random_state=seed,
                                        stratify=None if name == "diabetes" else y)
    if name == "text":
        vocab = TfidfVectorizer(max_features=4096)
        a = torch.tensor(vocab.fit_transform(a).toarray()).float()
        b = torch.tensor(vocab.transform(b).toarray()).float()
    else:
        a, b = standardize(torch.tensor(a).float(), torch.tensor(b).float())
    return a, torch.tensor(train), b, torch.tensor(test)


class Columns(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.offset = nn.Parameter(torch.randn(columns, 64)*.2)
        self.slope = nn.Parameter(torch.randn(columns, 64)*.2)

    def forward(self, x):
        return self.offset + self.slope*x[..., None]


class Probe(nn.Module):
    def __init__(self, name, columns, classes, seed, source=None, *, scratch=False):
        super().__init__()
        torch.manual_seed(seed)
        self.core = Transition(64, 4)
        self.population = Population(64, 16)
        if source is not None:
            self.core.load_state_dict(source.core.state_dict())
            self.population.load_state_dict(source.population.state_dict())
        self.core.requires_grad_(scratch)
        self.population.requires_grad_(scratch)
        if name in ("fashion", "audio"):
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1),
                nn.GELU(), nn.Flatten(2))
        elif name == "text":
            self.encoder = nn.Sequential(nn.Linear(columns, 256), nn.Unflatten(1, (4, 64)))
        else:
            self.encoder = Columns(columns)
        self.vote = nn.Linear(64, 1)
        self.head = nn.Linear(64, classes)

    def forward(self, x):
        evidence = self.encoder(x)
        if x.ndim == 4:
            evidence = evidence.transpose(1, 2)
        h = self.core.seed.expand(len(x), -1, -1)
        valid = torch.ones_like(h[..., 0], dtype=torch.bool)
        idle = valid[:, 0].clone()
        for i in range(4):
            h, active, _ = self.core.advance(evidence, h, False, valid)
            idle = idle & ~active.bool().any(1)
            if i < 3:
                h, valid, _, _ = self.population(h, valid)
        weights = self.vote(h).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(1)
        return self.head((weights[..., None]*h).sum(1)), idle


def score(z, truth, idle, scale):
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite predictions")
    stats = dict(n=len(z), idle=float(idle.float().mean()))
    if scale is None:
        stats.update(correct=int((z.argmax(1) == truth).sum()), ce=float(F.cross_entropy(z, truth)))
    else:
        mean, std = scale
        error = z[:, 0]*std+mean-truth
        stats.update(mae=float(error.abs().mean()), rmse=float(error.square().mean().sqrt()))
    return stats


def fit(name, data, seed, source, scratch):
    x, y, test, truth = data
    scale = None
    if name == "diabetes":
        y = y.float()
        scale = (y.mean(), y.std())
        y = (y-scale[0])/scale[1]
    classes = 1 if scale else int(y.max())+1
    model = Probe(name, x.size(1), classes, seed, source, scratch=scratch).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(100):
        if name in ("fashion", "audio", "text"):
            ids = torch.randint(len(x), (256,), generator=rng, device=x.device)
        else:
            ids = slice(None)
        opt.zero_grad()
        out, _ = model(x[ids])
        loss = F.mse_loss(out[:, 0], y[ids]) if scale else F.cross_entropy(out, y[ids])
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    model.eval()
    with torch.inference_mode():
        z, idle = zip(*(model(batch) for batch in test.split(256)))
        metrics = score(torch.cat(z), truth, torch.cat(idle), scale)
    return model, metrics


def run(folder, output):
    output.mkdir()
    with (output/"scores.jsonl").open("x") as log:
        for seed in SEEDS:
            pets = Pets()
            path = folder/f"scaling/pets/adaptive-{seed}.pt"
            pets.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            sources = {"random": None, "pets": pets}
            data = {}
            for name in (*DOMAINS, "iris", "cancer", "diabetes"):
                data[name] = tuple(t.cuda() for t in dataset(name, seed, folder))

            def trial(target, origin):
                scratch = origin == "scratch"
                model, result = fit(target, data[target], seed,
                                    None if scratch else sources[origin], scratch)
                row = dict(seed=seed, target=target, source=origin,
                           train=len(data[target][0]), **result)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if scratch and target in DOMAINS:
                    sources[target] = model.cpu()
                    torch.save(model.state_dict(), output/f"{target}-{seed}.pt")

            for target in data:
                trial(target, "random")
                if target not in ("fashion", "audio", "text"):
                    trial(target, "pets")
                trial(target, "scratch")
            for target in DOMAINS:
                for origin in DOMAINS:
                    if target != origin:
                        trial(target, origin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.30)
    run(args.folder, args.output)
