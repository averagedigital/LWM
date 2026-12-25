import pytest
import torch

from loops.induction import Generator, episode, transform


def test_disjoint_edges_coefficients_and_queries():
    train = episode(128, 8, 41, False)
    held = episode(128, 8, 41, True)
    for data in (train, held):
        x,y,q,t,rule = data
        assert x.shape == (128,8,4) and q.shape == (128,32,4)
        torch.testing.assert_close(y,transform(rule,x))
        torch.testing.assert_close(t,transform(rule,q))
        assert not (x[:,:,None]==q[:,None]).all(-1).any()
    assert ((train[-1][:,1]-train[-1][:,0])%4 != 3).all()
    assert ((held[-1][:,1]-held[-1][:,0])%4 == 3).all()
    assert ((train[-1][:,2].abs()-1).abs() >= .1).all()
    assert ((held[-1][:,2].abs()-1).abs() < .1).all()
    for a,b in zip(held,episode(128,8,41,True)):
        torch.testing.assert_close(a,b)


@pytest.mark.parametrize("kind", ["edges","pooled"])
def test_induce_from_examples_reuse_after_examples_disappear(kind):
    torch.manual_seed(29)
    m = Generator(kind)
    x,y,q,t,_ = episode(5, 8, 3, True)
    z = m.induce(x,y)
    torch.testing.assert_close(z,m.induce(x.flip(1),y.flip(1)))
    pred = m.apply_slot(z,q)
    assert pred.shape == t.shape
    (pred-t).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.encoder.parameters())
    x.zero_()
    y.zero_()
    torch.testing.assert_close(m.apply_slot(z.detach(),q[:,:1]),pred[:,:1])
    with pytest.raises(ValueError):
        m.induce(x[:,:0],y[:,:0])


def test_shared_pair_generator_is_coordinate_equivariant():
    x,y,q,_,_=episode(8,4,31,True)
    p=torch.tensor([3,1,0,2])
    m=Generator("edges")
    expected=m.apply_slot(m.induce(x,y),q)
    actual=m.apply_slot(m.induce(x[:,:,p],y[:,:,p]),q[:,:,p])
    torch.testing.assert_close(actual,expected[:,:,p])


def test_digit_tasks_are_valid_distinct_and_exact():
    from loops.induction_bench import digit_tasks
    x,y,q,t,r = digit_tasks(64,8,7,"cpu")
    assert not (x[:,:,None]==q[:,None]).all(-1).any()
    for v in (x,y,q,t):
        assert v.abs().max() <= 1
        torch.testing.assert_close(v*3,(v*3).round())
    torch.testing.assert_close(transform(r,x),y)
    torch.testing.assert_close(transform(r,q),t)


def test_decision_heads_only_receive_observations_and_codes():
    from loops.induction_bench import features, interaction
    x,y,q,t,_=episode(32,8,2,True)
    m=Generator("edges")
    z=m.induce(x,y)
    stats=features(m,x,y,z)
    assert stats.size(0)==32 and torch.isfinite(stats).all()
    assert interaction(z,z.roll(1,0)).shape==(32,4,2)
    torch.testing.assert_close(stats,features(m,x.flip(1),y.flip(1),z))


def test_compatibility_pools_all_interactions():
    from loops.induction_bench import compatibility
    torch.manual_seed(9)
    net=torch.nn.Linear(2,1)
    p=torch.rand(16,4,2,requires_grad=True)
    logits=compatibility(net,p,"sum")
    torch.testing.assert_close(logits,compatibility(net,p.flip(1),"sum"))
    logits.sum().backward()
    assert p.grad.abs().sum(-1).gt(0).all()


def test_nonpolynomial_stress_uses_same_tasks():
    x,y,q,t,r=episode(32,8,7,True)
    a,b,c,d,s=episode(32,8,7,True,family="oscillatory")
    torch.testing.assert_close(a,x)
    torch.testing.assert_close(q,c)
    torch.testing.assert_close(r,s)
    assert (t-d).abs().max()>.3


def test_execution_plan_combines_only_independent_slots_before_arguments():
    from loops.induction_bench import plan, execute_plan
    m = Generator("edges").eval()
    x,y,q,_,_=episode(8,8,7,True)
    a=m.induce(x,y)
    b=a.roll(1,0)
    mask=torch.arange(8)%2==0
    first=m.apply_slot(a,q)
    combined=first+m.apply_slot(b,q)-q
    serial=m.apply_slot(b,first)
    prepared=plan(m,a,b,mask)
    assert prepared[1].size(0)==4
    a.zero_()
    b.zero_()
    torch.testing.assert_close(execute_plan(m,prepared,q),torch.where(mask[:,None,None],combined,serial))
