import pytest
import torch

from transfer.matrix import Probe, group_split, reviews, score
from vision.segmentation.model import Pets


def test_transfer_only_copies_dynamic_workspace():
    torch.manual_seed(113)
    source = Pets()
    a = Probe("wine", 13, 3, 17)
    b = Probe("wine", 13, 3, 17, source)
    for name in ("core", "population"):
        module = getattr(b, name)
        for actual, expected in zip(module.parameters(), getattr(source, name).parameters(), strict=True):
            assert not actual.requires_grad
            torch.testing.assert_close(actual, expected)
    for name in ("encoder", "vote", "head"):
        for x, y in zip(getattr(a, name).parameters(), getattr(b, name).parameters(), strict=True):
            assert y.requires_grad
            torch.testing.assert_close(x, y)
    x = torch.randn(7, 13)
    out, idle = b(x)
    assert out.shape == (7, 3) and idle.shape == (7,)
    out.sum().backward()
    assert b.head.weight.grad.abs().sum() > 0
    torch.testing.assert_close(out[:1], b(x[:1])[0], atol=1e-5, rtol=1e-5)


def test_audio_split_holds_out_whole_speakers():
    speakers = list("abcdef")*3
    for seed in (17, 29, 41):
        train, test = group_split(speakers, seed)
        assert sorted(train+test) == list(range(18))
        assert len(test) == 6
        assert not {speakers[i] for i in train} & {speakers[i] for i in test}
        assert (train, test) == group_split(speakers, seed)


def test_reviews_deduplicate_before_splitting():
    assert reviews(["OK!\t1", "ok!  \t1", "bad\t0"]) == {"ok!": 1, "bad": 0}
    with pytest.raises(ValueError):
        reviews(["bad\t2"])


def test_score_reports_original_units_and_idle_fraction():
    result = score(torch.tensor([[0.], [1.]]), torch.tensor([10., 14.]),
                   torch.tensor([True, False]), (10., 2.))
    assert result["mae"] == 1 and result["idle"] == .5
    assert result["rmse"] == pytest.approx(2**.5)
    with pytest.raises(ValueError):
        score(torch.tensor([[float("nan"), 1.]]), torch.tensor([1]), torch.tensor([False]), None)


def test_scratch_and_control_have_matched_initial_weights():
    for name, shape in (("fashion", (2, 1, 28, 28)), ("audio", (2, 1, 32, 32)),
                        ("text", (2, 25))):
        baseline = Probe(name, shape[1], 2, 29)
        trainable = Probe(name, shape[1], 2, 29, scratch=True)
        assert all(p.requires_grad for p in trainable.parameters())
        x = torch.randn(shape)
        z, idle = trainable(x)
        assert z.shape == (2, 2)
        torch.testing.assert_close((z, idle), baseline(x))


def test_closed_gates_are_reported_on_every_example():
    model = Probe("wine", 13, 3, 41)
    with torch.no_grad():
        model.core.activate.weight.zero_()
        model.core.activate.bias.copy_(torch.tensor([1., -1.]))
    logits, idle = model(torch.randn(5, 13))
    assert idle.all()
    torch.testing.assert_close(logits, logits[:1].expand_as(logits))
