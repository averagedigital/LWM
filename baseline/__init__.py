"""Current spoken motion reference, with CPU inference on one clip."""
import torch

from transfer.ablation import render
from transfer.motion import Motion, WORDS, question, synthesize


def load(folder, seed):
    model = Motion()
    model.load_state_dict(torch.load(folder/f"{seed}-contrastive.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def answer(model, frames, prompt, voice):
    if frames.shape != (9, 56, 60) or prompt.shape != (768,):
        raise ValueError("expected nine 56x60 frames and one encoded question")
    if not isinstance(voice, int) or not 0 <= voice < model.style.num_embeddings:
        raise ValueError("unknown output voice")
    if not torch.isfinite(frames).all() or not torch.isfinite(prompt).all():
        raise ValueError("nonfinite input")
    h, _ = model(model.video(frames[None], prompt[None]))
    word = WORDS[model.text(h).argmax().item()]
    image = model.image(h).view(28, 28).clamp(0, 1)
    spec = render(model, h, torch.tensor([voice])).view(1, 65, 65)
    return word, image, synthesize(spec)[0]
