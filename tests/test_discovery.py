import pytest
import torch

from loops.discovery import Discovery, sample


def test_new_topology_and_split():
    x,y,q,t = sample(12,8,16,17,"diamond")
    for a,b in zip((x,y,q,t),sample(12,8,16,17,"diamond")):
        torch.testing.assert_close(a,b)
    assert not (x[:,:,None]==q[:,None]).all(-1).any()
    assert ((x-y).abs().amax(1)>0).sum(1).eq(3).all()
    assert not torch.equal(t,sample(12,8,16,17,"diamond","sine")[-1])
    with pytest.raises(ValueError):
        sample(2,3,8,0,"diamond")


@pytest.mark.parametrize("width",[4,7,12])
def test_variable_width_and_permutation(width):
    torch.manual_seed(29)
    m = Discovery()
    x,y,q,t = sample(5,width,12,17,"chain")
    w = m.induce(x,y)
    assert w.shape == (5,4*width,width)
    pred = m.execute(w,q,3)
    pred[-1].sub(t).square().mean().backward()
    for block in (m.basis,m.route):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters())
    perm = torch.randperm(width)
    other = m.induce(x.flip(1)[:,:,perm],y.flip(1)[:,:,perm])
    torch.testing.assert_close(m.execute(other,q[:,:,perm],3),pred[:,:,:,perm],atol=.002,rtol=.002)
    with pytest.raises(ValueError):
        m.induce(x,y[:,:2])


def test_identity_and_no_target_copy():
    m = Discovery()
    x,y,q,t = sample(6,5,8,41,"fork")
    torch.testing.assert_close(m.execute(m.induce(x,x),q,3)[-1],q)
    w = m.induce(x,y).view(6,2,5,2,5)
    assert not w.diagonal(dim1=2,dim2=4).any()


def test_paired_protocol_and_frozen_evaluation():
    from loops.discovery_bench import evaluate, train
    torch.manual_seed(17)
    m = Discovery()
    train(m,17,False,steps=3)
    m.eval().requires_grad_(False)
    before = [p.clone() for p in m.parameters()]
    results = evaluate(m,sample(12,6,8,701,"parallel",trace=True),5)
    assert len(results["rounds"])==5
    assert 0<=results["slot_exact"]<=1
    assert results["slots"]<=60
    assert results["truth"]==3
    for p,q in zip(m.parameters(),before):
        torch.testing.assert_close(p,q)


def test_slot_measurement_counts_edges_including_shared_destinations():
    from loops.discovery_bench import slot_metrics
    x,y,q,t,edges = sample(6,8,16,51,"diamond",trace=True)
    assert edges.sum((1,2)).eq(4).all()
    assert edges.any(1).sum(1).eq(3).all()
    w = torch.zeros(6,2,8,2,8)
    w[:,0,:,0,:] = edges
    w[:,1,:,0,:] = edges
    stats = slot_metrics(w.flatten(1,3),edges)
    assert stats["slot_exact"]==1 and stats["edge_exact"]==1
    assert stats["truth"]==stats["slots"]==4
    stats = slot_metrics(w.flatten(1,3),edges.transpose(1,2))
    assert stats["edge_exact"]==0 and stats["slot_exact"]==1
