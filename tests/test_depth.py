import torch

from loops.depth import diagnose, history, progress, report, select
from transfer.motion import Motion


def test_native_two_round_prediction_is_preserved():
    torch.manual_seed(29)
    m = Motion().eval()
    x = torch.randn(6, 64)
    states = history(m, x, 8)
    torch.testing.assert_close(states[:, 1], m(x)[0])
    torch.testing.assert_close(states[:, :2], history(m, x, 2))
    torch.testing.assert_close(states[:, 0], history(m, x, 2, fixed=True)[:, 0])


def test_repairs_and_pair_success_are_distinct():
    truth = torch.tensor([0, 1, 1, 0])
    pred = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 0]])
    rows = report(pred, truth)
    assert rows[0]["pair"] == 0
    assert rows[1]["pair"] == .5 and rows[1]["accuracy"] == .75
    assert rows[1]["fixed"] == 2 and rows[1]["broken"] == 1


def test_penalty_never_rewards_worsening_the_previous_step():
    loss = torch.tensor([[1., 2., .5]], requires_grad=True)
    progress(loss).backward()
    assert loss.grad[0, 0] == 0 and loss.grad[0, 1] > 0 and loss.grad[0, 2] == 0


def test_verifier_keeps_first_best_without_labels():
    preds = torch.tensor([[1, 2, 0], [3, 5, 6]])
    scores = torch.tensor([[.7, .7, .5], [.1, .9, .2]])
    assert select(preds, scores).tolist() == [1, 5]


def test_diagnostics_do_not_mutate_predictions_or_count_nonerrors():
    torch.manual_seed(17)
    m = Motion().eval()
    x = torch.randn(10, 64)
    preds = m.text(history(m, x, 8)).argmax(-1)
    target = preds[:, 0]
    stats = diagnose(m, x, target)
    expected = ((preds[:, :-1] == target[:, None]) & (preds[:, 1:] != target[:, None])).sum()
    assert stats["broken"] == int(expected)
    assert all(0 <= stats[k] <= stats["broken"] for k in ("skip_population", "skip_links"))
    torch.testing.assert_close(m.text(history(m, x, 8)).argmax(-1), preds)


def test_diagnostic_attribution_partitions_errors():
    torch.manual_seed(29)
    m = Motion().eval()
    x = torch.randn(50, 64)
    target = m.text(history(m, x, 1)[:, 0]).argmax(-1)
    result = diagnose(m, x, target)
    assert result["population_already_wrong"] + result["lost_in_update"] == result["broken"]
    assert result["saved_by_prior_votes"] <= result["lost_in_update"]
