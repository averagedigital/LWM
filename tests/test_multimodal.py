import pytest
import torch

from transfer.multimodal import Model, loss, pairs, spectrum, synthesize


def test_questions_cover_both_orders_without_equal_digits():
    y = torch.arange(10).repeat(20)
    a, b = pairs(y, 2, torch.Generator().manual_seed(17))
    assert len(a) == 180
    assert (y[a] != y[b]).all()
    counts = torch.bincount(y[a]*10+y[b], minlength=100).view(10, 10)
    assert torch.equal(counts, 2*(1-torch.eye(10)))


def test_held_out_paths_do_not_supervise_video_or_cross_reconstruction():
    y = torch.arange(4)
    h = torch.randn(4, 4, 64, requires_grad=True)
    model = Model()
    x = torch.rand(4, 784)
    s = torch.rand(4, 65*65)
    for align in (False, True):
        total = loss(model, h, y, x, s, align)
        for head, allowed in ((model.audio, {0, 2}), (model.image, {0, 1})):
            grad = torch.autograd.grad(total, head.weight, create_graph=True, retain_graph=True)[0]
            paths = torch.autograd.grad(grad.square().sum(), h, retain_graph=True)[0]
            assert set(paths.abs().sum((1, 2)).nonzero().flatten().tolist()) == allowed


def test_waveform_reconstruction_preserves_tone():
    signal = torch.sin(torch.arange(4096)*torch.pi/8)[None]
    audio = synthesize(spectrum(signal))
    assert audio.shape == signal.shape and torch.isfinite(audio).all()
    assert spectrum(audio).mean(-1).argmax().item() == 8


def test_wrong_sample_rate_rejected_by_both_protocols(tmp_path):
    import io
    import wave
    from zipfile import ZipFile

    from transfer.matrix import audio_data
    from transfer.multimodal import speech

    clip = io.BytesIO()
    with wave.open(clip, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(1024))
    path = tmp_path/"digits.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("0_speaker_0.wav", clip.getvalue())
    for load in (speech, audio_data):
        with pytest.raises(ValueError, match="8 kHz"):
            load(path)


def test_word_control_uses_prediction_and_requires_both_answers():
    from transfer.multimodal import via_word_pair

    truth = torch.tensor([0, 0, 0, 1, 1, 1])
    predicted = torch.tensor([0, 1, 0, 1, 1, 2])
    assert via_word_pair(predicted, truth, torch.tensor([0, 1, 1])) == pytest.approx(2/3)
