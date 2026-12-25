import pytest
import torch

from loops.reasoning import examples


@pytest.mark.parametrize("kind", ["loop", "perceiver", "operators", "fixed", "routed", "population", "both"])
def test_processor_equivariance_and_finite_gradients(kind):
    from loops.processors import Processor
    torch.manual_seed(29)
    x,e,y,q,_ = examples(4,4,36)
    m=Processor(kind)
    z,_=m(x,e,3,3)
    assert z.shape == (3,4,10,2)
    order=torch.randperm(10)
    permuted,_=m(x[:,order],order.argsort()[e[:,order]],3,3)
    torch.testing.assert_close(z[:,:,order],permuted,atol=2e-5,rtol=2e-5)
    z.square().mean().backward()
    assert m.head.weight.grad.norm() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_no_future_information_for_local_operators():
    from loops.processors import Processor
    x,e,y,q,_=examples(8,8,7,task=0)
    m=Processor("operators")
    z,_=m(x,e,7,7)
    x[:,:,:2]=x[:,:,:2].flip(-1)
    other,_=m(x,e,7,7)
    torch.testing.assert_close(z[:,torch.arange(8),q],other[:,torch.arange(8),q])


def test_adaptive_processor_training(tmp_path):
    from loops.processors import run
    with pytest.raises(ValueError, match="supervision"):
        run(tmp_path/"invalid", "unknown")
    assert not (tmp_path/"invalid").exists()
