import pytest
import torch

from arithmetic.controller import Controller, targets
from arithmetic.lwm import digits, examples


def test_counterfactual_labels_and_boundary():
    x = torch.tensor([[99, 0], [59, 41], [0, 0]])
    action, source, answer = targets(x)
    # 9 in the units column cannot receive an incoming carry.
    assert action[0, :2].tolist() == [0, 2]
    assert action[1, :2].tolist() == [1, 2]
    assert action[2].tolist() == [0]*8
    assert source.tolist() == [8, 0, 1, 2, 3, 4, 5, 6]
    assert torch.equal(answer, digits(x.sum(1), 9))


def test_sparse_matches_dense_and_runs_less_work():
    net = Controller()
    x = examples(64, 82)
    # Simulate a learned policy with an unresolved chain of length two.
    actions = torch.tensor([[1, 2, 2, 0, 1, 0, 0, 0]]).repeat(len(x), 1)
    source = torch.tensor([8, 0, 1, 2, 3, 4, 5, 6])
    values, work = net.resolve(actions, source)
    dense, full = net.resolve(actions, source, dense=True)
    assert torch.equal(values, dense)
    assert values[0].tolist() == [1, 1, 1, 0, 1, 0, 0, 0]
    assert work[0].tolist() == [2, 2, 3]
    assert full[0, 2] == 56


def test_no_extra_work_and_cycle_error():
    net = Controller()
    actions = torch.zeros(1, 8, dtype=torch.long)
    source = torch.arange(8)
    _, work = net.resolve(actions, source)
    assert work.tolist() == [[0, 0, 0]]
    with pytest.raises(RuntimeError, match="unresolved"):
        net.resolve(actions + 2, source)


def test_trainable():
    net = Controller()
    x = examples(16, 92)
    loss = net.loss(x)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_answer_only_learns_without_routing_labels(monkeypatch):
    def forbidden(*args):
        raise AssertionError("routing labels requested")
    monkeypatch.setattr("arithmetic.controller.targets", forbidden)
    net = Controller()
    x = examples(128, 611)
    loss = net.answer_loss(x)
    torch.testing.assert_close(loss, net.answer_loss(x.flip(0)))
    loss.backward()
    for p in net.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_all_legal_dependency_patterns():
    from itertools import product
    rows = torch.tensor([[first, *rest] for first in (0, 1, 2)
                         for rest in product(range(3), repeat=7)])
    expected = rows.clone()
    expected[:, 0].masked_fill_(rows[:, 0] == 2, 0)
    for i in range(1, 8):
        expected[:, i] = torch.where(rows[:, i] == 2, expected[:, i-1], rows[:, i])
    for dense in (False, True):
        got, work = Controller.resolve(rows, torch.tensor([8, 0, 1, 2, 3, 4, 5, 6]), dense)
        assert torch.equal(got, expected)
        assert work[:, 1].max() == 7


def test_eight_requests_reach_boundary():
    source = torch.tensor([8, 0, 1, 2, 3, 4, 5, 6])
    for dense in (False, True):
        got, _ = Controller.resolve(torch.full((1, 8), 2), source, dense)
        assert not got.any()
