import pytest
import torch

from vision.segmentation.rounds import Recurrent, budget, objective


def set_updates(model, enabled):
    with torch.no_grad():
        model.core.activate.weight.zero_()
        model.core.activate.bias.copy_(torch.tensor([0., 1. if enabled else -1.]))


def test_closed_gate_preserves_state():
    m = Recurrent("residual")
    set_updates(m, False)
    for step in m.trace(torch.randn(2, 3, 64, 64), 4):
        torch.testing.assert_close(step.before, step.state)


def test_paired_depth_schedules():
    for step in range(1, 9):
        assert budget("one", 0, 30, step) == 1
        assert budget("eight", 0, 30, step) == 8
        assert budget("staged", 14, 30, step) == 1
        for mode in ("mixed", "conditioned", "staged", "residual", "fixed"):
            assert budget(mode, 15, 30, step) == step


def test_depth_changes_only_conditioned_prefix():
    torch.manual_seed(17)
    x = torch.randn(2, 3, 64, 64)
    for mode in ("mixed", "conditioned"):
        m = Recurrent(mode).eval()
        set_updates(m, True)
        a = next(m.trace(x, 1)).context
        b = next(m.trace(x, 8)).context
        assert torch.equal(a, b) == (mode == "mixed")
        with pytest.raises(ValueError):
            list(m.trace(x, 9))


def test_terminal_only_loss_and_trainable_memory():
    torch.manual_seed(29)
    m = Recurrent("residual")
    set_updates(m, True)
    x = torch.randn(3, 3, 64, 64)
    labels = [torch.arange(3)%2, torch.arange(3), torch.ones(3, 64, 64)]
    history = list(m.trace(x, 4))
    end = history[-1]
    expected = m.errors(end.context, end.pixels, labels).mean()
    actual = objective(m, x, labels, 4)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    for block in (m.condition, m.retain, m.core.read):
        assert sum(p.grad.abs().sum() for p in block.parameters()) > 0
    assert all(p.grad is None for p in m.stop.parameters())
