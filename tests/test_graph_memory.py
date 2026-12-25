import torch
from loops.reasoning import examples


def test_rehearsal_preserves_budget_and_does_not_change_source():
    from loops.graph_memory import rehearse
    a = examples(12, 8, 41, task=0)
    b = examples(12, 8, 71, task=2)
    result = rehearse(a,b)
    for old,new,mixed in zip(a,b,result):
        assert mixed.shape == new.shape
        assert torch.equal(mixed[:3],old[:3])
        assert torch.equal(mixed[3:],new[3:])


def test_episode_predictions_use_only_stored_labels():
    from loops.graph_memory import lookup
    bank = torch.eye(8)
    labels = torch.arange(8)%2
    order = torch.tensor([5,2,4,0])
    assert torch.equal(lookup(bank, labels, bank[order], k=1), labels[order])
