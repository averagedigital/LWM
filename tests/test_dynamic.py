import pytest
import torch

from core.dynamic import Population
from vision.segmentation.model import Pets


def test_birth_merge_capacity_and_padding():
    torch.manual_seed(7)
    pop = Population(8, 5)
    h = torch.randn(2, 3, 8)
    valid = torch.tensor([[True, True, True], [True, False, False]])
    with torch.no_grad():
        pop.action.weight.zero_()
        pop.action.bias.copy_(torch.tensor([0., 8., 0.]))
        out, mask, births, merges = pop(h, valid)
        assert mask.sum(1).tolist() == [5, 2]
        assert births.tolist() == [2, 1] and not merges.any()
        assert not torch.equal(out[1, 0], out[1, 1])
        pop.action.bias.copy_(torch.tensor([0., 0., 8.]))
        small, mask, births, merges = pop(out, mask)
        assert small.shape == (2, 1, 8)
        assert merges.tolist() == [4, 1] and not births.any()
        torch.testing.assert_close(small[0, 0], out[0].mean(0))


def test_independent_readouts_and_finished_tasks_leave_batch():
    torch.manual_seed(9)
    net = Pets().eval()
    x = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        for i, stop in enumerate(net.stop):
            stop.weight.zero_()
            stop.bias.fill_(10 if i != 1 else -10)
        once, _ = net.predict(x, 1)
        out, stats = net.predict(x, 3)
        assert stats["steps"].tolist() == [[1, 3, 1]]*3
        assert stats["forced"].tolist() == [[False, True, False]]*3
        for i in (0, 2):
            torch.testing.assert_close(out[i], once[i])
        assert out[2].shape == (3, 64, 64)
        alone, _ = net.predict(x[:1], 3)
        for a, b in zip(out, alone):
            torch.testing.assert_close(a[:1], b, atol=1e-5, rtol=1e-4)
        with pytest.raises(ValueError):
            net.predict(x, 0)


def test_task_loss_trains_population_and_all_stops():
    torch.manual_seed(17)
    net = Pets()
    x = torch.randn(6, 3, 64, 64)
    loss = net.loss(x, (torch.arange(6)%2, torch.arange(6), torch.randint(0, 2, (6,64,64))), 3, 0.)
    loss.backward()
    for m in [net.population.action, *net.stop]:
        assert m.weight.grad.isfinite().all() and m.weight.grad.abs().sum() > 0


def test_split_overlap_is_rejected(tmp_path):
    from vision.segmentation.train import splits
    folder = tmp_path / "annotations"
    folder.mkdir()
    for split in ("trainval", "test"):
        (folder / (split+".txt")).write_text("pet_1 2 1 1\n")
    with pytest.raises(ValueError, match="duplicate"):
        splits(tmp_path)


def test_mask_metric_ignores_border():
    from vision.segmentation.train import scores
    labels = torch.tensor([0])
    logits = torch.tensor([[2., 0.]])
    mask = torch.tensor([[[1, 0, -1]]])
    values = scores([logits, logits, torch.ones_like(mask)], (labels, labels, mask))
    assert values == [1., 1., .5]
