import torch

from vision.segmentation.budget import best_depth, fixed
from vision.segmentation.decisions import route
from vision.segmentation.model import Pets
from vision.segmentation.refinement import states


def test_fixed_exits_use_independent_optima_and_earliest_tie():
    depths = best_depth([[.9, .1, .2], [.9, .2, .8], [.7, .3, .1]])
    assert depths == [1, 3, 2]
    torch.manual_seed(17)
    m = Pets().eval()
    x = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        history = list(states(m, x, 3))
        out = fixed(m, x, depths)
        for i, t in enumerate(depths):
            pixels, ctx = history[t-1]
            torch.testing.assert_close(out[i], m.decode(i, ctx[:, i], pixels))


def test_joint_preserves_best_before_stop_and_compacts_finished_samples():
    torch.manual_seed(29)
    model = Pets().eval()
    x = torch.randn(2, 3, 64, 64)
    values = iter([torch.tensor([[-1., -1., -1.], [1., -1., 1.]]),
                   torch.tensor([[-1., 1., 1.]]), torch.ones(1, 3)])
    ranks = iter([torch.ones(2, 3), torch.tensor([[0., 2., 2.]]), torch.tensor([[3., 3., 0.]])])
    out, chosen, stopped = route(model, x, 3, value=lambda c: next(values), selector=lambda c: next(ranks))
    assert stopped.tolist() == [[1, 1, 1], [2, 1, 3]]
    assert chosen.tolist() == [[1, 1, 1], [1, 1, 2]]
    expected = fixed(model, x, [1, 1, 2])
    for a, b in zip(out, expected):
        torch.testing.assert_close(a[1], b[1], atol=1e-5, rtol=1e-4)
