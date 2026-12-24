import pytest
import torch

from vision.segmentation.round_analysis import geometry, exits, risk, compare, fit_heads
from vision.segmentation.rounds import Recurrent


def test_rank_similarity_and_padding():
    h = torch.tensor([[[1., 0.], [0., 1.], [9., 9.]], [[1., 0.], [1., 0.], [0., 0.]]])
    rank, cosine = geometry(h, torch.tensor([[True, True, False]]*2))
    torch.testing.assert_close(rank, torch.tensor([2., 1.]))
    torch.testing.assert_close(cosine, torch.tensor([0., 1.]))


def test_policy_cannot_select_after_exit():
    stop = torch.tensor([[[False, True], [True, False], [False, False]]])
    quality = torch.tensor([[[2., 1.], [1., 4.], [9., 8.]]])
    assert exits(stop, quality).tolist() == [[0, 0]]
    assert exits(stop).tolist() == [[1, 0]]
    assert exits(torch.zeros_like(stop)).tolist() == [[2, 2]]


def test_expected_loss_charges_all_survivors_at_limit():
    errors = torch.tensor([[[1.], [3.], [7.]]])
    assert risk(torch.zeros_like(errors), errors).item() == pytest.approx(3.)


def test_fix_and_regression_counts_ignore_mask_borders():
    labels = [torch.tensor([0, 1]), torch.tensor([1, 0]), torch.tensor([[[1, -1]], [[1, -1]]])]
    a = [torch.eye(2), torch.eye(2), torch.tensor([[[-1., 1.]], [[1., -1.]]])]
    b = [a[0].flip(0), a[1].flip(0), -a[2]]
    result = compare(a, b, labels)
    assert result["better"] == [0, 2, 1]
    assert result["worse"] == [2, 0, 1]


def test_frozen_heads_train_on_context_only():
    torch.manual_seed(17)
    m = Recurrent("staged").eval()
    x = torch.randn(4, 3, 64, 64)
    data = [x, torch.arange(4)%2, torch.arange(4), torch.ones(4, 64, 64)]
    old = {k: v.clone() for k, v in m.state_dict().items()}
    heads = fit_heads(m, data, epochs=2)
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, old[k])
    assert set(heads) == {"stop", "value", "selector"}
    for head in heads.values():
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_held_out_scores_and_fixed_exits():
    from vision.segmentation.round_analysis import evaluate, diagnostics
    torch.manual_seed(29)
    m = Recurrent('conditioned').eval()
    x = torch.randn(4, 3, 64, 64)
    data = [x, torch.arange(4)%2, torch.arange(4), torch.ones(4, 64, 64)]
    heads = fit_heads(m, data, epochs=1)
    result = evaluate(m, data, heads, [1, 2, 8])
    assert result['fixed'] == [result['prefix'][t][i] for i, t in enumerate([0, 1, 7])]
    assert result['budgets'][-1] == result['prefix'][-1]
    assert all(1 <= t <= 8 for t in result['combined']['steps'])
    assert all(v >= -1e-6 for v in result['oracle_gap'])
    assert all(s['grad'] >= 0 and 1 <= s['live'] <= 16 for s in diagnostics(m, data))
