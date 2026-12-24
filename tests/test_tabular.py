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


def test_frozen_transfer_keeps_fresh_adapters_and_blocks_core_gradients():
    from transfer.vision_tabular import frozen
    from vision.model import Classifier
    source = Classifier("policy")
    a = frozen(5, 17, source.state_dict())
    b = frozen(5, 17, None)
    torch.testing.assert_close(a.core.seed, source.block.seed)
    assert not torch.equal(a.core.seed, b.core.seed)
    for left, right in [(a.offset,b.offset), (a.slope,b.slope), (a.core.head.weight,b.core.head.weight)]:
        torch.testing.assert_close(left, right)
    objective(a(torch.randn(12, 5)), torch.randn(12), 0).backward()
    assert a.slope.grad.abs().sum() > 0 and a.core.head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for k, p in a.core.named_parameters() if not k.startswith("head."))


def test_classification_transfer_pairs_start_with_identical_adapters():
    from transfer.vision_tabular import frozen
    from vision.model import Classifier
    state = Classifier("policy").state_dict()
    a, b = [frozen(5, 17, checkpoint, classes=3) for checkpoint in (None, state)]
    torch.testing.assert_close(a.core.head.weight, b.core.head.weight)
    torch.testing.assert_close(a.offset, b.offset)
    z = b(torch.randn(9, 5))[-1].output
    assert z.shape == (9, 3)
    torch.nn.functional.cross_entropy(z, torch.arange(9)%3).backward()
    assert b.offset.grad.abs().sum() > 0 and b.core.head.weight.grad.abs().sum() > 0
    assert b.core.seed.grad is None
