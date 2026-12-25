"""Spoken questions about two moving digits, with independent output voices."""
import argparse
import json
from pathlib import Path
import wave

import torch
from torch import nn
from torch.nn import functional as F

from transfer.ablation import contrastive, render, speaker_split, symmetric, voice_scores
from transfer.matrix import SEEDS, group_split
from transfer.multimodal import (Model, WORDS, accuracy, batches, judge, pairs, spectrum,
                                 speech, synthesize)
from vision.data import read


def clip(images, top_direction):
    offsets = (2*top_direction-1)[:, None, None] * torch.arange(-8, 9, 2)[None, :, None]
    left = 16 + offsets*torch.tensor([1, -1])
    columns = left[..., None, None] + torch.arange(28)
    pixels = images[:, None].expand(-1, 9, -1, -1, -1)
    return images.new_zeros(len(images), 9, 2, 28, 60).scatter_(
        -1, columns.expand_as(pixels), pixels).flatten(2, 3)


def question(path):
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (8000, 1, 2):
            raise ValueError("expected mono 8 kHz PCM16")
        data = bytearray(wav.readframes(wav.getnframes()))
    signal = torch.frombuffer(data, dtype=torch.int16).float()
    peak = signal.abs().max()
    if not peak:
        raise ValueError("silent question")
    end = int((signal.abs() > peak*.015).nonzero()[-1, 0])+1
    tail = F.pad(signal[:end]/peak, (max(0, 4800-end), 0))[-4800:]
    return F.adaptive_avg_pool2d(spectrum(tail[None]), (24, 32)).flatten()


def questions(folder, seed):
    names = sorted({p.stem.split("-")[0] for p in folder.glob("*-*-left.wav")})
    train, test = group_split(names, seed)
    features = torch.stack([question(folder/f"{name}-{rate}-{side}.wav")
                            for name in names for rate in (145, 160, 175, 190, 205)
                            for side in ("left", "right")]).view(6, 5, 2, -1)
    return features[train].flatten(0, 1), features[test].flatten(0, 1)


class Motion(Model):
    def __init__(self):
        super().__init__()
        del self.word
        self.question = nn.Sequential(nn.Linear(768, 32), nn.GELU(), nn.Linear(32, 8))
        self.track = nn.Linear(9, 8, bias=False)
        self.style = nn.Embedding(4, 128)
        nn.init.zeros_(self.style.weight)

    def video(self, frames, question):
        # Use the known lane layout and central alignment of the synthetic clips.
        mass = frames.view(-1, 9, 2, 28, 60).sum(3)
        center = (mass*torch.arange(60)).sum(-1)/mass.sum(-1).clamp_min(1e-6)
        track = (center-center.mean(1, keepdim=True)).transpose(1, 2)/8
        logits = (self.track(track)*self.question(question)[:, None]).sum(-1)
        appearance = self.visual(frames[:, 4, :, 16:44].reshape(-1, 2, 784))
        return (appearance*logits.softmax(1)[..., None]).sum(1)


def objective(m, h, x, s, y, voices, separate):
    loss = symmetric(h) + F.mse_loss(m.image(h[0]), x)
    loss = loss + F.mse_loss(render(m, h[1], voices), s.flatten(1))
    loss = loss + F.cross_entropy(m.text(h[0].detach()), y)
    return loss + contrastive(h, y) if separate else loss


def train(data, output):
    output.mkdir(parents=True)
    images, labels = read(data/"mnist", "train", 60000)
    sounds, digits, speakers = speech(data/"digits.zip")
    for seed in SEEDS:
        ids, _, voices = speaker_split(speakers, seed)
        prompts, _ = questions(data/"questions", seed)
        for separate in (False, True):
            torch.manual_seed(seed)
            m = Motion()
            opt = torch.optim.AdamW(m.parameters(), lr=.002)
            rng = torch.Generator().manual_seed(seed+100)
            for y, x, s, frames, lane, idx in batches(images.flatten(1), labels, sounds[ids], digits[ids], seed):
                direction = torch.randint(2, lane.shape, generator=rng)
                video = clip(frames.view(-1, 2, 28, 28), direction)
                ask = prompts[torch.randint(len(prompts), lane.shape, generator=rng), lane ^ direction]
                h, _ = m(torch.cat((m.visual(x), m.listen(s), m.video(video, ask))))
                error = objective(m, h.view(3, len(y), 64), x, s, y, voices[idx], separate)
                if not torch.isfinite(error):
                    raise ValueError("nonfinite training loss")
                opt.zero_grad()
                error.backward()
                opt.step()
            name = "contrastive" if separate else "symmetric"
            torch.save(m.state_dict(), output/f"{seed}-{name}.pt")
            print(seed, name, float(error.detach()), flush=True)


def joint_pair(text, image, audio, truth):
    correct = (text == truth) & (image == truth) & (audio == truth)
    return float(correct.view(len(audio), 2, -1).all(1).float().mean())


@torch.inference_mode()
def measure(m, frames, prompts, truth, visual, acoustic, identity, folder):
    folder.mkdir()
    video = frames.repeat(2, 1, 1, 1)
    h, idle = m(m.video(video, prompts))
    text = m.text(h).argmax(1)
    image = m.image(h).view(-1, 1, 28, 28).clamp(0, 1)
    predicted = visual(image).argmax(1)
    reversed_h, _ = m(m.video(video.flip(1), prompts))
    reversed_y = truth.view(2, -1).flip(0).flatten()
    still, _ = m(m.video(video[:, 4:5].expand_as(video), prompts))
    same, _ = m(m.video(video, prompts[:len(frames)].repeat(2, 1)))
    digits, speakers = [], []
    for i in range(4):
        z = render(m, h, torch.full_like(truth, i))
        waves = torch.cat([synthesize(chunk.view(-1, 65, 65)) for chunk in z.split(128)])
        features = spectrum(waves)[:, None]
        digits.append(acoustic(features).argmax(1))
        speakers.append(identity(features).argmax(1))
        for side, index in (("left", 0), ("right", len(frames))):
            with wave.open(str(folder/f"{side}-{i}.wav"), "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", ""))
                wav.writeframes(bytes((waves[index]*32767).short().view(torch.uint8).tolist()))
    audio = torch.stack(digits)
    result = voice_scores(audio, torch.stack(speakers), truth)
    result.update(text=accuracy(text, truth), image=accuracy(predicted, truth),
                  text_pair=float((text == truth).view(2, -1).all(0).float().mean()),
                  joint_pair=joint_pair(text, predicted, audio, truth),
                  triple=float(((text == truth) & (predicted == truth) & (audio == truth)).float().mean()),
                  reversed_text=accuracy(m.text(reversed_h).argmax(1), reversed_y),
                  still_text=accuracy(m.text(still).argmax(1), truth),
                  repeated_question=accuracy(m.text(same).argmax(1), truth),
                  idle=float(idle.float().mean()))
    torch.save(dict(video=frames[0].clone(), images=image[::len(frames)].clone()),
               folder/"example.pt")
    result["example"] = [dict(truth=int(truth[i]), text=WORDS[text[i]], image=int(predicted[i]),
                              audio=audio[:, i].tolist()) for i in (0, len(frames))]
    return result


def evaluate(data, output):
    images, labels = read(data/"mnist", "train", 60000)
    test, y = read(data/"mnist", "t10k", 10000)
    sounds, digits, speakers = speech(data/"digits.zip")
    for seed in SEEDS:
        ids, held, voices = speaker_split(speakers, seed)
        _, prompts = questions(data/"questions", seed)
        visual = judge(images, labels, seed)
        real = sounds[ids, None]
        acoustic = judge(real, digits[ids], seed)
        split = torch.arange(len(ids)) % 5 == 0
        identity = judge(real[~split], voices[~split], seed)
        with torch.no_grad():
            calibration = dict(speaker=accuracy(identity(real[split]).argmax(1), voices[split]),
                               audio=accuracy(acoustic(sounds[held, None]).argmax(1), digits[held]))
        rng = torch.Generator().manual_seed(seed)
        a, b = pairs(y, 2, rng)
        direction = torch.randint(2, a.shape, generator=rng)
        frames = clip(test[torch.stack((a, b), 1)].squeeze(2), direction)
        truth = torch.where(direction.bool(), torch.stack((y[b], y[a])), torch.stack((y[a], y[b])))
        ask = prompts[torch.arange(len(a)) % len(prompts)].transpose(0, 1).flatten(0, 1)
        for mode in ("symmetric", "contrastive"):
            folder = output/f"{seed}-{mode}"
            m = Motion()
            m.load_state_dict(torch.load(folder.with_suffix(".pt"), weights_only=True))
            scores = measure(m.eval(), frames, ask, truth.flatten(), visual, acoustic, identity, folder)
            row = dict(seed=seed, mode=mode, calibration=calibration, **scores)
            (folder/"scores.json").write_text(json.dumps(row, indent=2, allow_nan=False))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.data, args.output)
    evaluate(args.data, args.output)
