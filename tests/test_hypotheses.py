import pytest
import torch

from loops.discovery import Discovery, sample
from loops.hypotheses import Pruner, choose, candidates


def test_pruning_preserves_permutation_and_can_only_remove():
    torch.manual_seed(17)
    m = Discovery()
    p = Pruner()
    x,y,_,_ = sample(10,6,12,101,"chain")
    w = m.induce(x,y)
    masked, logits = p(w)
    assert ((masked==0)|(masked==w)).all()
    assert logits.shape==(10,6,6)
    perm = torch.randperm(6)
    def reorder(v):
        return v.reshape(10,2,6,2,6)[:,:,perm][:,:,:,:,perm].flatten(1,3)
    torch.testing.assert_close(p(reorder(w))[0],reorder(masked))


def test_select_only_by_demonstrations_and_refit():
    torch.manual_seed(29)
    m = Discovery()
    p = Pruner()
    x,y,_,_ = sample(8,4,16,22,"fork")
    bank = candidates(m,p,x,y)
    assert bank.shape==(8,3,16,4)
    selected,ids = choose(m,p,x,y)
    torch.testing.assert_close(selected,bank[torch.arange(8),ids])
    with pytest.raises(ValueError):
        choose(m,p,x[:,:2],y[:,:2])
    expected = m.execute(selected,x,3)[-1]
    x.zero_()
    assert torch.isfinite(expected).all()


def test_selection_minimizes_validation_error_before_refitting():
    torch.manual_seed(41)
    m = Discovery()
    p = Pruner()
    x,y,_,_ = sample(24,5,12,327,"join")
    _,ids = choose(m,p,x,y)
    errors = []
    for w in candidates(m,p,x[:,:9],y[:,:9]).unbind(1):
        pred = m.execute(w,x[:,9:],4)[-1]
        errors.append((pred-y[:,9:]).square().mean((1,2)))
    torch.testing.assert_close(ids,torch.stack(errors).argmin(0))
