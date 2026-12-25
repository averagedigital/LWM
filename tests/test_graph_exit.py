import torch


def test_compact_exit_matches_full_batch_at_chosen_step():
    from loops.graph_exit import compact
    from loops.reasoning import Block, examples
    m = Block().eval()
    x,e,_,q,_=examples(12,8,1)
    q[:6] = 0
    z,_=m(x,e,8,8)
    calls=[]
    def gate(features):
        calls.append(len(features))
        return torch.arange(len(features))%2==0
    predicted,steps=compact(m,x,e,q,gate)
    expected=z[steps-1,torch.arange(12),q].argmax(1)
    assert torch.equal(predicted,expected)
    assert calls == [12,6,3,1]
    assert steps.sum()==sum(calls)


def test_exit_distribution_forces_remainder_and_charges_later_steps():
    from loops.graph_exit import probabilities
    p=probabilities(torch.zeros(2,3))
    torch.testing.assert_close(p,torch.tensor([[.5,.25,.125,.125]]*2))


def test_exit_must_meet_held_accuracy_floor():
    import pytest
    from loops.graph_exit import select_exit
    with pytest.raises(ValueError, match="accuracy"):
        select_exit([(.91, 2, 0, 0, None)], .95)
    assert select_exit([(.96, 7), (.95, 4), (.93, 1)], .95) == (.95, 4)
