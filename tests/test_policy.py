import torch
import pytest

from core.adaptive import Adaptive, objective


def test_controller_gets_task_gradients_without_action_labels():
    torch.manual_seed(17)
    m = Adaptive(16, 3, 5)
    x = torch.randn(8, 9, 16)
    trace = list(m.iterate(x, 4))
    assert trace[0].branches.shape == (8, 5, 3)
    assert all(t.output.shape == (8, 3) for t in trace)
    loss = objective(trace, torch.arange(8) % 3, 0)
    loss.backward()
    for module in (m.stop, m.activate, m.router, m.critic):
        assert sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None) > 0


@pytest.mark.parametrize("outputs", [1, 5])
def test_adaptive_prediction_matches_first_learned_stop(outputs):
    torch.manual_seed(3)
    net = Adaptive(16, outputs, 6).eval()
    x = torch.randn(13, 9, 16)
    with torch.no_grad():
        trace = list(net.iterate(x, 4))
        pred, stats = net.predict(x, 4)
    stopped = torch.stack([t.stop.argmax(-1) == 1 for t in trace])
    stopped[-1] = True
    first = stopped.long().argmax(0)
    expected = torch.stack([t.output for t in trace])[first, torch.arange(len(x))]
    torch.testing.assert_close(pred, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stats["rounds"], first+1)
    assert (stats["updates"] <= 6*(first+1)).all()
    assert (stats["edges"] <= 36*(first+1)).all()
    with pytest.raises(ValueError):
        net.predict(x, 0)


def test_one_round_charges_only_live_work():
    torch.manual_seed(9)
    net = Adaptive(16, 1, 6)
    x = torch.randn(4, 8, 16)
    trace = list(net.iterate(x, 1))
    y = torch.randn(4)
    loss = objective(trace, y, 0)
    torch.testing.assert_close(loss, (trace[0].output.flatten()-y).square().mean())
    assert objective(trace, y, .1) > loss


def test_image_policy_has_only_label_supervision():
    from vision.model import Classifier
    m = Classifier("policy")
    x = torch.randn(4, 1, 28, 28)
    loss = objective(m(x), torch.arange(4), .002)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert m.eval().adaptive(x)[0].shape == (4, 10)


def test_policy_statistics_track_individual_choices():
    from vision.policy import report
    torch.manual_seed(4)
    model = Adaptive(16, 3, 5).eval()
    x = torch.randn(10, 7, 16)
    y = torch.arange(10) % 3
    with torch.inference_mode():
        pred, stats = model.predict(x, 4)
        trace = list(model.iterate(x, 4))
        result = report(pred, stats, trace, y)
    assert sum(result["exits"]) == len(y)
    assert result["correct"] == int((pred.argmax(1) == y).sum())
    assert result["updates"] == float(stats["updates"].float().mean())


def test_random_budget_control_is_exact_permutation_expectation():
    from vision.policy import expected_correct
    # Two equal assignments give either two or zero correct predictions.
    assert expected_correct([0, 2], [1, 1]) == 1
    assert expected_correct([2, 5], [0, 6]) == 5
    assert expected_correct([4, 1], [3, 1]) == 3.25


def test_learned_stop_cannot_be_overridden_by_confidence_threshold():
    from vision.model import Classifier
    with pytest.raises(ValueError):
        Classifier("policy").eval().adaptive(torch.randn(2, 1, 28, 28), threshold=.95)


def test_rejected_training_mode_does_not_change_encoder():
    from vision.model import Classifier
    m = Classifier("policy").train()
    before = {k: v.clone() for k, v in m.named_buffers()}
    with pytest.raises(ValueError):
        m.adaptive(torch.randn(2, 1, 28, 28))
    for k, v in m.named_buffers():
        torch.testing.assert_close(v, before[k])
