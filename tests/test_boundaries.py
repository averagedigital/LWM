import pytest
import torch


def test_teacher_preserves_order_and_handles_cancellation():
    from loops.boundaries import stream, run_slots, teacher
    a,b = torch.eye(4)[0,:,None] @ torch.eye(4)[1,None], torch.eye(4)[1,:,None] @ torch.eye(4)[2,None]
    ops = torch.stack([torch.stack([a,b,-a]),torch.stack([a,-a,b])])
    pairs, labels = teacher(ops)
    assert labels.tolist() == [[True,False],[False,False]]
    assert torch.equal(pairs[:,0,0],ops[:,0].flatten(1))
    slots, lengths, _ = stream(ops, lambda p: torch.ones(len(p)))
    assert lengths.tolist() == [3,3]
    x = torch.randn(2,5,4)
    torch.testing.assert_close(run_slots(slots,lengths,x,"tanh"),x+x.tanh()@a+
        (x+x.tanh()@a).tanh()@ops[:,1]+(x+x.tanh()@a+(x+x.tanh()@a).tanh()@ops[:,1]).tanh()@ops[:,2])


@pytest.mark.parametrize("kind", ["mlp","gru","transformer","shared"])
def test_budget_and_reuse(kind):
    from loops.boundaries import Controller, stream, run_slots
    torch.manual_seed(29)
    m = Controller(kind)
    ops = torch.randn(7,8,4,4)*.1
    slots,n,logp = stream(ops,m,budget=4,sample=True)
    assert slots.shape == (7,4,4,4) and n.eq(4).all()
    logp.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters())
    x = torch.randn(7,12,4)
    y = run_slots(slots,n,x,"sin")
    ops.zero_()
    torch.testing.assert_close(y[:,:2],run_slots(slots,n,x[:,:2],"sin"))
    with pytest.raises(ValueError):
        stream(ops,m,budget=9)


def test_disjoint_programs_and_novel_edges():
    from loops.boundaries import generate
    for d in (8,128,256):
        train = generate(32,d,15,False,False)
        test = generate(32,d,16,True,False)
        assert torch.equal(test,generate(32,d,16,True,False))
        assert not ((train[:,:-1,0,1]==1)&(train[:,1:,1,2]==1)).any()
        assert ((test[:,:-1,0,1]==1)&(test[:,1:,1,2]==1)).any(1).all()
        novel = generate(32,d,16,True,True)
        assert not (test.abs()*novel.abs()).any()


def test_teacher_and_uniform_have_same_budget_but_different_answers():
    from loops.boundary_bench import evaluate, uniform
    from loops.boundaries import analytical, generate, run_slots
    ops = generate(32,8,7,True,False)
    x = torch.randn(32,32,4)
    y = run_slots(ops,torch.full((32,),8),x,"tanh")
    r = evaluate(ops,x,y,"tanh",analytical,None)
    assert r["accuracy"] == 1 and r["mean"] < 8
    lengths = torch.arange(1,9).repeat(4)
    a = uniform(ops,lengths)
    torch.testing.assert_close(a.sum(1),ops.sum(1))
    assert a[lengths==1,1:].eq(0).all()


def test_smooth_controller_trains_every_coordinate_and_respects_relabeling():
    from loops.boundaries import Controller
    torch.manual_seed(17)
    m = Controller("smooth")
    p = torch.rand(12,2,4,4,requires_grad=True)
    order = torch.tensor([3,1,0,2])
    z = m(p.flatten(2))
    torch.testing.assert_close(z,m(p[:,:,order][:,:,:,order].flatten(2)))
    z.sum().backward()
    assert p.grad.abs().sum(-1).gt(0).all()


def test_branching_stream_has_new_strengths_and_multiple_destinations():
    from loops.boundary_bench import branching
    a = branching(32,16,19)
    assert a.shape == (32,16,4,4)
    assert set(a.abs().unique().tolist()) == {0.,.5,1.5}
    assert (a.ne(0).any(0).any(0).sum(1)>1).any()
    assert a.diagonal(dim1=-2,dim2=-1).eq(0).all()


def test_relabeling_preserves_teacher_and_diversifies_edges():
    from loops.boundaries import analytical, generate, teacher
    from loops.boundary_bench import relabel
    p,y = teacher(generate(24,8,7,False,False))
    p = p.flatten(0,1)
    result = relabel(p,torch.Generator().manual_seed(7))
    assert not torch.equal(result,p)
    assert torch.equal(analytical(result),y.flatten())
    assert result[:,1].abs().sum(0).count_nonzero() == 12


def test_scale_probe_changes_only_policy_features():
    from loops.boundary_bench import support_policy
    from loops.boundaries import Controller, stream
    torch.manual_seed(5)
    ops = torch.randn(4,8,4,4)
    m = Controller("smooth")
    probe = support_policy(m)
    pair = ops[:,:2].flatten(2)
    torch.testing.assert_close(probe(pair),probe(pair*3.5))
    slots,_,_ = stream(ops,probe)
    torch.testing.assert_close(slots.sum(1),ops.sum(1))
