import pytest
import torch

from vision.scaling import ScaleModel, parse, WIDTHS


def test_binary_uses_fine_label_and_channel_order():
    raw = bytes([5, 92])+bytes(1024)+bytes([255])*1024+bytes(1024)
    x, y = parse(raw, 1)
    assert y.tolist() == [92]
    assert x.shape == (1, 3, 32, 32) and x[0, 1].min() == 255
    for bad in (raw[1:], bytes([5, 100])+raw[2:]):
        with pytest.raises(ValueError):
            parse(bad, 1)


def test_scaling_matches_parameter_budgets_and_reuses_weights():
    for width, target in zip(WIDTHS, (100000, 500000, 2000000, 5000000), strict=True):
        counts = []
        for kind in ("transformer", "one", "four"):
            model = ScaleModel(kind, width)
            counts.append(sum(p.numel() for p in model.parameters()))
        assert counts[1] == counts[2]
        assert max(counts)/min(counts) < 1.05
        assert all(abs(n/target-1) < .1 for n in counts)


@pytest.mark.parametrize("kind", ["transformer", "one", "four"])
def test_scaling_gradients(kind):
    torch.manual_seed(17)
    m = ScaleModel(kind, WIDTHS[0])
    out = m(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 100)
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())


def test_measure_loads_the_requested_weights(tmp_path):
    from vision.scaling import restore
    torch.manual_seed(29)
    model = ScaleModel("one", 68).eval()
    x = torch.randn(4, 3, 32, 32)
    torch.save(model.state_dict(), tmp_path/"one-68-17.pt")
    saved = restore(tmp_path, "one", 68, 17)
    assert not saved.training
    torch.testing.assert_close(saved(x), model(x))
    with pytest.raises(FileNotFoundError):
        restore(tmp_path, "four", 68, 17)
