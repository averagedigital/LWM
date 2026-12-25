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


def test_symmetric_alignment_treats_every_input_equally():
    from transfer.ablation import symmetric

    h = torch.eye(4)[:, None].requires_grad_()
    assert symmetric(h).item() == pytest.approx(1)
    grad, = torch.autograd.grad(symmetric(h), h)
    assert (grad.abs().sum(-1) > 0).all()
    z = torch.randn(4, 3, 64)
    torch.testing.assert_close(symmetric(z), symmetric(z[[2, 0, 3, 1]]))
    assert symmetric(z[:1].expand(3, -1, -1)).abs() < 1e-6


@pytest.mark.parametrize("mode", ["nonverbal", "contrastive"])
def test_no_word_training_has_no_text_gradient(mode):
    from transfer.ablation import build, objective

    model = build(mode, 17)
    batch = (torch.arange(4), torch.rand(4, 784), torch.rand(4, 65, 65),
             torch.rand(4, 2, 784), torch.tensor([0, 1, 0, 1]), torch.arange(4))
    objective(model, batch, mode).backward()
    assert model.word.weight.grad is None and model.text.weight.grad is None
    for layer in (model.question, model.audio, model.image):
        assert layer.weight.grad.abs().sum() > 0


def test_matched_mlp_and_voice_controls():
    from transfer.ablation import build, render

    base, mlp, voice = [build(mode, 29) for mode in ("symmetric", "mlp", "voice")]
    assert not any(isinstance(m, torch.nn.GRUCell) for m in mlp.modules())
    assert abs(sum(p.numel() for p in base.parameters()) -
               sum(p.numel() for p in mlp.parameters())) < 100
    for name in ("visual", "sound", "word", "question", "audio", "image", "text"):
        for p, q in zip(getattr(base, name).parameters(), getattr(mlp, name).parameters(), strict=True):
            torch.testing.assert_close(p, q)
    h = torch.rand(1, 64).expand(4, -1)
    ids = torch.arange(4)
    torch.testing.assert_close(render(voice, h, ids), base.audio(h))
    render(voice, h, ids)[0].sum().backward()
    assert voice.style.weight.grad[0].abs().sum() > 0
    assert voice.style.weight.grad[1:].count_nonzero() == 0


def test_voice_pairs_cannot_mix_speakers_or_questions():
    from transfer.ablation import voice_scores

    truth = torch.tensor([1, 2, 3, 4])
    digits = torch.tensor([[1, 2, 3, 0], [1, 2, 0, 4]])
    ids = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0]])
    scores = voice_scores(digits, ids, truth)
    assert scores["audio_pair"] == .5
    assert scores["audio"] == .75
    assert scores["speaker"] == .5
    assert scores["joint"] == .375
    assert scores["all_voices"] == .5


def test_contrastive_separates_distinct_digits_without_word_order():
    from transfer.ablation import contrastive

    y = torch.tensor([2, 2, 7, 7])
    h = torch.eye(10)[y].expand(3, -1, -1)
    assert contrastive(h, y) < contrastive(torch.ones_like(h), y)
    assert contrastive(h, y) < contrastive(torch.stack((h[0], h[1], h[2].flip(0))), y)
    torch.testing.assert_close(contrastive(h, y), contrastive(h.flip(0), 9-y))


def test_speaker_ids_stay_aligned_with_training_rows():
    from transfer.ablation import speaker_split

    names = list("fedcbaabcdef")
    train, held, ids = speaker_split(names, 17)
    assert {names[i] for i in held} == {"a", "b"}
    assert [names[i] for i in train] == ["cdef"[i] for i in ids]
