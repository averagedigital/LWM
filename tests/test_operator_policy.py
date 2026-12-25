import pytest
import torch

from loops.composition import Hybrid, apply_slots, compile_slots
from loops.operator_workspace import programs


@pytest.mark.parametrize("dynamic", [False, True])
def test_routing_uses_only_operator_states_and_trains(dynamic):
    from loops.operator_policy import Policy, ACTIONS
    torch.manual_seed(17)
    m = Policy(dynamic)
    h = torch.randn(10,8,32)
    logits, splits, merges = m(h)
    assert logits.shape == (10,len(ACTIONS))
    assert ((8+splits-merges >= 1) & (8+splits-merges <= 16)).all()
    logits.square().mean().backward()
    if dynamic:
        assert m.population.action.weight.grad.norm() > 0
    else:
        assert not splits.any() and not merges.any()


def test_selected_programs_execute_without_rereading_sources():
    from loops.operator_policy import ACTIONS, prepare_selected, answer_selected
    m = Hybrid(True)
    with torch.no_grad():
        m.ops.weight.normal_(0, .13)
    ids = programs(len(ACTIONS),16,17,True)
    x = torch.randn(len(ids),4,4)
    expected = torch.cat([apply_slots(m, compile_slots(m, ids[i:i+1], n, t), x[i:i+1])
                          for i,(n,t) in enumerate(ACTIONS)])
    bank = prepare_selected(m, ids, torch.arange(len(ids)))
    assert sum(slots.size(0)*slots.size(1) for _,slots in bank) == sum(n for n,_ in ACTIONS)
    ids.zero_()
    torch.testing.assert_close(answer_selected(m,bank,x),expected)
