import pytest
import torch

from vision.segmentation.convergence import build, loss, predict, plateau


@pytest.mark.parametrize("kind", ["cnn", "transformer", "one", "four", "eight", "adaptive"])
def test_joint_experiment_trains_encoder_and_three_tasks(kind):
    torch.manual_seed(17)
    m = build(kind)
    x = torch.randn(4, 3, 64, 64)
    labels = [torch.arange(4)%2, torch.arange(4), torch.ones(4, 64, 64)]
    loss(m, kind, x, labels).backward()
    assert m.encoder[0].weight.grad.abs().sum() > 0
    assert all(head.weight.grad.abs().sum() > 0 for head in m.head)
    out = predict(m.eval(), kind, x)
    assert [z.shape for z in out] == [(4, 2), (4, 37), (4, 64, 64)]


def test_plateau_needs_a_full_window_and_ignores_small_fluctuations():
    assert not plateau([.5]*5)
    assert plateau([.5, .49, .504, .5, .5, .499])
    assert not plateau([.5]*5+[.51])


def test_adaptive_work_reports_shared_depth_and_forced_first_control():
    from vision.segmentation.convergence import adaptive_work
    torch.manual_seed(17)
    m = build("adaptive").eval()
    x = torch.randn(4, 3, 64, 64)
    y = [torch.arange(4)%2, torch.arange(4), torch.ones(4, 64, 64)]
    with torch.no_grad():
        for i, stop in enumerate(m.stop):
            stop.weight.zero_()
            stop.bias.fill_(-10 if i == 1 else 10)
    stats = adaptive_work(m, [x, *y])
    assert stats["steps"] == [1, 8, 1] and stats["work"] == 8
    assert len(stats["first"]) == 3 and all(0 <= v <= 1 for v in stats["first"])
