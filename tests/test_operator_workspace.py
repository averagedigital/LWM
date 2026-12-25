import pytest
import torch

from loops.operator_workspace import Workspace, programs, execute, KINDS


def test_order_and_held_pair():
    x = torch.tensor([[[1., 2., 3., 4.]]])
    torch.testing.assert_close(execute(torch.tensor([[0, 1]]), x), torch.tensor([[[2., 3., 1., 4.]]]))
    torch.testing.assert_close(execute(torch.tensor([[1, 0]]), x), torch.tensor([[[3., 1., 2., 4.]]]))
    for held in (True, False):
        ids = programs(200, 8, 37, held)
        assert torch.equal(ids, programs(200, 8, 37, held))
        assert (((ids[:, :-1] == 0) & (ids[:, 1:] == 1)).any(1) == held).all()
    with pytest.raises(ValueError):
        programs(1, 1, 5, True)


@pytest.mark.parametrize("kind", KINDS)
def test_slot_can_be_moved_and_reused(kind):
    torch.manual_seed(7)
    model = Workspace(kind).eval()
    ids = programs(6, 8, 3, False)
    x = torch.randn(6, 4, 4)
    slot = model.prepare(ids)
    pred = model.answer(slot, x)
    assert pred.shape == x.shape
    torch.testing.assert_close(model.answer(slot.roll(1, 0), x), torch.cat([
        model.answer(slot[i:i+1], x[(i+1)%6].unsqueeze(0)) for i in range(6)]).roll(1, 0))
    torch.testing.assert_close(model.answer(slot, x[:, :1]), pred[:, :1])
    pred.square().mean().backward()
    if kind != "repeat":
        ids.zero_()
        torch.testing.assert_close(model.answer(slot.detach(), x), pred)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_matrix_control_composition_order():
    model = Workspace("matrix")
    a,b = torch.randn(2, 5, 16)
    x = torch.randn(5, 32, 4)
    torch.testing.assert_close(model.answer(model.compose(a,b),x), model.answer(b,model.answer(a,x)),
                               atol=1e-5,rtol=1e-5)


def test_changed_only_success_and_precision_boundary():
    from loops.operator_bench import score, intervention
    x = torch.zeros(2, 2, 4)
    donor = x.clone()
    donor[1] = 1
    assert score(x+.1,x)["accuracy"] == 1
    assert score(x+.11,x)["accuracy"] == 0
    assert intervention(donor, x, donor) == 1
    assert intervention(x, x, donor) == 0


def test_identical_donor_has_no_intervention_score():
    from loops.operator_bench import intervention
    x = torch.zeros(3, 5, 4)
    assert intervention(x, x, x) is None


def test_consistency_compares_two_independently_prepared_halves():
    from loops.operator_bench import consistency
    torch.manual_seed(29)
    ids = programs(8, 7, 9, False)
    x = torch.randn(8, 3, 4)
    m = Workspace("operator")
    loss = consistency(m, ids, x)
    assert loss > 0
    loss.backward()
    assert m.combine.weight.grad.norm() > 0
    assert consistency(Workspace("matrix"), ids, x) < 1e-10


def test_replay_respects_primitive_order():
    from loops.operator_bench import replay
    m = Workspace("operator")
    ids = torch.tensor([[0, 1], [1, 0]])
    x = torch.randn(2, 4, 4)
    first = m.answer(m.prepare(ids[:, :1]), x)
    torch.testing.assert_close(replay(m, ids, x), m.answer(m.prepare(ids[:, 1:]), first))
