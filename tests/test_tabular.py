import torch

from tabular.regression import standardize, Regressor
from core.adaptive import objective


def test_standardization_excludes_test_rows():
    train = torch.tensor([[1., 5.], [3., 1.]])
    test = torch.tensor([[99., 3.]])
    x, z = standardize(train, test)
    torch.testing.assert_close(x.mean(0), torch.zeros(2))
    torch.testing.assert_close(z, torch.tensor([[97., 0.]]))


def test_feature_values_reach_task_loss():
    torch.manual_seed(17)
    m = Regressor(5)
    x = torch.randn(10, 5, requires_grad=True)
    objective(m(x), torch.randn(10), .002).backward()
    assert x.grad.abs().sum(0).gt(0).all()
