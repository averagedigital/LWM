import torch

from core.dynamic import Population
from vision.segmentation.rounds import Recurrent, budget, diversity


def test_restrictions_mask_actions_before_ranking():
    h = torch.randn(2, 4, 8)
    valid = torch.tensor([[True]*4, [True, True, False, False]])
    for enabled, bias, expected in [
        ("split", [0., 1., 2.], [6, 4]),
        ("merge", [0., 2., 1.], [1, 1]),
    ]:
        pop = Population(8, 6, actions=enabled)
        with torch.no_grad():
            pop.action.weight.zero_()
            pop.action.bias.copy_(torch.tensor(bias))
        z, mask, add, sub = pop(h, valid)
        assert mask.sum(1).tolist() == expected
        assert (sub if enabled == "split" else add).sum() == 0
        z.sum().backward()
        assert torch.isfinite(pop.action.weight.grad).all()


def test_study_preserves_sampling_and_initial_weights():
    for mode in ("fixed", "split", "merge", "staged", "decorrelate", "votes"):
        assert budget(mode, 13, 28, 7) == 1
        assert budget(mode, 14, 28, 7) == 7
        torch.manual_seed(17)
        m = Recurrent(mode)
        torch.manual_seed(17)
        original = Recurrent("staged")
        for a, b in zip(m.parameters(), original.parameters(), strict=True):
            torch.testing.assert_close(a, b)


def test_diversity_penalties_ignore_padding_and_singletons():
    h = torch.eye(3)[None].requires_grad_()
    valid = torch.tensor([[True, True, False]])
    for mode in ("votes", "decorrelate"):
        assert diversity(h, valid, mode).item() == 0
        assert diversity(h[:, :1], valid[:, :1], mode).item() == 0
        same = h.sum(-1, keepdim=True).expand_as(h)
        loss = diversity(same, valid, mode)
        assert loss > 0
        loss.backward()
        assert torch.isfinite(h.grad).all()
