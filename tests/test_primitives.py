import pytest
import torch

from loops.primitives import KINDS, Primitive, examples, adapt


@pytest.mark.parametrize("kind",KINDS)
def test_induce_once_apply_without_examples(kind):
    torch.manual_seed(41)
    x,y,q,t = examples(8,24,17,"chirp")
    assert not (x[:,:,None]==q[:,None]).all(-1).any()
    m = Primitive(kind)
    z = m.induce(x,y)
    pred = m.apply_slot(z,q)
    assert pred.shape == t.shape
    (pred-t).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with torch.no_grad():
        other = m.induce(x.flip(1),y.flip(1))
        torch.testing.assert_close(m.apply_slot(other,q),pred,atol=.002,rtol=.002)
        x.zero_()
        y.zero_()
        torch.testing.assert_close(m.apply_slot(z,q[:,:5]),pred[:,:5],atol=.001,rtol=.001)


def test_expand_only_failed_demonstrations():
    from loops.discovery import Discovery
    torch.manual_seed(17)
    m = Primitive("generated")
    base = Discovery().basis
    x,y,q,_ = examples(6,24,29,"wave")
    y[::2] = 0
    pred,need = adapt(m,base,x,y,q)
    assert need.tolist()==[False,True,False,True,False,True]
    torch.testing.assert_close(pred[::2],torch.zeros_like(pred[::2]))
    torch.testing.assert_close(pred[need],m.apply_slot(m.induce(x[need],y[need]),q[need]))
    with pytest.raises(ValueError):
        adapt(m,base,x[:,:2],y[:,:2],q)


def test_detector_reports_false_alarms_and_fixed_query_count():
    from loops.discovery import Discovery
    from loops.primitive_bench import evaluate
    torch.manual_seed(29)
    x,y,q,t = examples(8,16,5,"base")
    results = evaluate(Primitive("generated"),Discovery().basis,(x,y*0,q,t*0))
    assert results["expanded"]==results["false_positive"]==0
    assert results["adaptive"]["all32"]==1
    assert results["missed"]==0


def test_conditional_correction_starts_from_the_static_basis():
    x,y,q,_ = examples(12,24,17,"wave")
    torch.manual_seed(29)
    fixed = Primitive("static")
    torch.manual_seed(29)
    adaptive = Primitive("residual")
    left = fixed.induce(x,y)
    right = adaptive.induce(x,y)
    torch.testing.assert_close(left,right)
    opt = torch.optim.AdamW(adaptive.parameters(),lr=.002)
    adaptive.apply_slot(right,q).square().mean().backward()
    opt.step()
    params = adaptive.induce(x,y)[:,:2]
    assert (params[0]-params[1]).abs().max()>0
