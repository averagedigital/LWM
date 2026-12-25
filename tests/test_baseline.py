import pytest
import torch

from baseline import answer, load
from transfer.motion import Motion
from transfer.tracking import Tracker


def test_baseline_restores_all_readouts_and_keeps_voice_local(tmp_path):
    torch.manual_seed(17)
    m = Motion()
    with torch.no_grad():
        m.style.weight[1, 64:] = .2
    torch.save(m.state_dict(), tmp_path/"17-contrastive.pt")
    with pytest.raises(FileNotFoundError):
        load(tmp_path, 17)
    (tmp_path/"tracking").mkdir()
    torch.save(Tracker().state_dict(), tmp_path/"tracking/tracker-17.pt")
    model = load(tmp_path, 17)
    frames, prompt = torch.rand(9, 56, 60), torch.rand(768)
    text, image, sound = answer(model, frames, prompt, 0)
    other, drawing, voice = answer(model, frames, prompt, 1)
    assert text == other and image.shape == (28, 28)
    torch.testing.assert_close(image, drawing)
    assert sound.shape == (4096,) and torch.isfinite(sound).all()
    assert not torch.equal(sound, voice)
    with pytest.raises(ValueError):
        answer(model, frames[:8], prompt, 0)
    with pytest.raises(ValueError):
        answer(model, frames, prompt, -1)
    with pytest.raises(FileNotFoundError):
        load(tmp_path, 29)
