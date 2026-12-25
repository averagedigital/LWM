import pytest
import torch


def test_available_masks_do_not_use_unresolved_targets():
    from loops.reasoning import examples, weights
    x, e, y, q, level = examples(12, 8, 41)
    w = weights("adaptive", level, q, 8, 0)
    assert w.shape == (8, 12, 18)
    assert not w[0].gather(1, q[:, None]).any()
    assert w[-1].all() and (w[1:] >= w[:-1]).all()
    rand = weights("random", level, q, 8, 0)
    assert (rand.sum(-1) == w.sum(-1)).all()
    assert not torch.equal(rand, w)
    last = weights("fade", level, q, 8, 1)
    assert last.sum() == len(q)
    assert last[-1].gather(1,q[:,None]).all()


def test_detach_limits_gradient_without_changing_prediction():
    from loops.reasoning import Block, examples
    x,e,*_ = examples(6, 8, 71)
    m = Block()
    full, _ = m(x,e,8,8)
    z,h = m(x,e,8,2)
    torch.testing.assert_close(full,z)
    g = torch.autograd.grad(z[-1].sum(),h,allow_unused=True)
    assert all(v is None or v.abs().sum()==0 for v in g[:-2])
    assert all(v.abs().sum()>0 for v in g[-2:])
    with pytest.raises(ValueError):
        m(x,e,8,0)


@pytest.mark.parametrize("kind",["plain","residual","gate","post","pre","rms","message","history","skip"])
def test_updates_preserve_prefix_and_do_not_see_future(kind):
    from loops.reasoning import Block, examples
    x,e,y,q,_ = examples(4,8,3,task=0)
    m=Block(kind)
    z,_=m(x,e,9,9)
    flip=x.clone()
    flip[:,:,:2]=x[:,:,:2].flip(-1)
    other,_=m(flip,e,7,7)
    idx=torch.arange(len(x))
    torch.testing.assert_close(z[:7,idx,q],other[:,idx,q])
    assert torch.isfinite(z).all()


def test_confirmation_compares_paired_fits_on_new_graphs():
    from loops.reasoning import confirm
    results = confirm(51, "cpu", updates=1)
    assert set(results) == {"final", "adaptive"}
    for record in results.values():
        assert record["rounds"] == 8
        assert {k: len(v["query"]) for k,v in record["scores"].items()} == {"8":8,"16":16,"64":64}
