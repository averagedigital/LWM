import gzip
import struct

import pytest
import torch

from core.workspace import LatentWorkspace
from vision.data import read, distort
from vision.model import Classifier


def test_slots_ignore_masked_inputs_and_readout_is_observational():
    torch.manual_seed(7)
    core = LatentWorkspace(16, 5).eval()
    x = torch.randn(3, 11, 16)
    fixed = core(x, 4)
    assert fixed.shape == (3, 5, 16)
    for h in core.iterate(x, 4):
        h.mean(1).softmax(-1)
    torch.testing.assert_close(h, fixed)
    pad = torch.arange(11).expand(3, -1) >= 7
    torch.testing.assert_close(core(x, 3, pad), core(x[:, :7], 3))
    with pytest.raises(ValueError):
        core(x, 0)
    with pytest.raises(ValueError):
        core(x, 2, torch.ones_like(pad))


@pytest.mark.parametrize("kind", ["cnn", "mlp", "transformer", "single", "lwm"])
def test_image_model(kind):
    torch.manual_seed(12)
    model = Classifier(kind)
    z = model(torch.randn(4, 1, 28, 28))
    assert z.shape == (4 if kind == "lwm" else 1, 4, 10)
    z.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_early_exit_matches_first_confident_prediction():
    torch.manual_seed(17)
    model = Classifier("lwm").eval()
    x = torch.randn(12, 1, 28, 28)
    with torch.no_grad():
        trace = model(x)
        confidence = trace.softmax(-1).amax(-1)
        threshold = confidence[0].median().item()
        ready = confidence >= threshold
        ready[-1] = True
        first = ready.long().argmax(0)
        logits, steps = model.adaptive(x, threshold)
    assert first.min() == 0 and first.max() > 0
    torch.testing.assert_close(steps, first+1)
    torch.testing.assert_close(logits, trace[first, torch.arange(len(x))], atol=1e-5, rtol=1e-5)


def test_idx_and_perturbations(tmp_path):
    p = tmp_path / "train-images-idx3-ubyte.gz"
    labels = tmp_path / "train-labels-idx1-ubyte.gz"
    p.write_bytes(gzip.compress(struct.pack(">IIII", 2051, 2, 28, 28)+bytes(range(196))*8))
    labels.write_bytes(gzip.compress(struct.pack(">II", 2049, 2)+bytes([1, 9])))
    x, y = read(tmp_path, "train", 2)
    assert x.shape == (2, 1, 28, 28) and y.tolist() == [1, 9]
    orig = x.clone()
    for mode in ("noise", "blur", "occlusion", "contrast", "missing"):
        z = distort(x, mode)
        assert not z.equal(orig) and z.equal(distort(x, mode))
        assert z.min() >= 0 and z.max() <= 1
    assert x.equal(orig)
    labels.write_bytes(gzip.compress(struct.pack(">II", 2049, 2)+bytes([1, 10])))
    with pytest.raises(ValueError):
        read(tmp_path, "train", 2)


def test_training_stream_is_paired_across_models():
    from vision.train import batches
    order = list(batches(1031, 17, "cpu"))
    torch.manual_seed(29)
    paired = list(batches(1031, 17, "cpu"))
    assert len(order) == 6*3
    assert all(a.equal(b) for a, b in zip(order, paired))
    assert not order[0].equal(order[3])
    for i in range(0, len(order), 3):
        assert torch.cat(order[i:i+3]).sort().values.equal(torch.arange(1031))


def test_changes_count_both_directions():
    from vision.evaluate import metrics
    y = torch.tensor([1, 0, 0, 1])
    first = torch.tensor([0, 1, 0, 1])
    assert metrics(torch.tensor([1, 1, 1, 1]), y, first) == dict(correct=2, fixed=1, broken=1)
