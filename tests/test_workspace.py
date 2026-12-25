import pytest
import torch

from loops.workspace import Workspace, solve, episode, KINDS


def test_hidden_order_and_splits():
    x,y,q,t = episode(32,8,7,"chain",True)
    assert x.shape==(32,8,4) and q.shape==(32,32,4)
    for a,b in zip((x,y,q,t),episode(32,8,7,"chain",True)):
        torch.testing.assert_close(a,b)
    assert not (x[:,:,None]==q[:,None]).all(-1).any()
    assert ((x-y).abs().amax(1)>0).sum(1).eq(3).all()
    assert not torch.equal(y,episode(32,8,7,"chain",False)[1])
    a,b,c,d=episode(32,16,7,"chain",True)
    torch.testing.assert_close(a[:,:8],x)
    torch.testing.assert_close(b[:,:8],y)
    torch.testing.assert_close(c,q)
    torch.testing.assert_close(d,t)


def test_local_fit_and_ordered_composition():
    g=torch.Generator().manual_seed(7)
    a=torch.randn(8,12,8,2,generator=g)
    b=torch.randn(8,2,4,generator=g)
    coeff,error=solve(a,a[:,:,0]@b)
    torch.testing.assert_close(coeff[:,0],b,atol=.002,rtol=.002)
    assert error[:,0].max()<1e-4
    m=Workspace("dynamic")
    x=torch.tensor([[[1.,0.,0.,0.]]])
    w=torch.zeros(1,16,4)
    w[0,0,1]=w[0,10,2]=w[0,12,3]=1
    class Identity(torch.nn.Module):
        def forward(self,x):
            return torch.cat((x,x*0),-1)
    m.basis=Identity()
    z=m.execute(w,x)
    torch.testing.assert_close(z[:,0,0],torch.tensor([[1.,1.,0.,0.],[1.,1.,1.,0.],[1.,1.,1.,1.]]))


@pytest.mark.parametrize("kind",KINDS)
def test_end_to_end_and_independent_query_reuse(kind):
    torch.manual_seed(7)
    x,y,q,t=episode(12,8,17,"chain",False)
    m=Workspace(kind)
    w,confidence,counts=m.induce(x,y)
    assert w.shape==(12,16,4) and confidence.shape==(12,3)
    assert ((counts>=1)&(counts<=8)).all()
    v=m.execute(w,q)
    assert v.shape==(3,12,32,4)
    (v[-1]-t).square().mean().add(confidence.square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.basis[0].weight.grad.norm()>0
    if kind=="dynamic":
        assert m.population.action.weight.grad.norm()>0
    m.eval()
    with torch.no_grad():
        other=m.induce(x.flip(1),y.flip(1))[0]
        torch.testing.assert_close(w,other,rtol=.001,atol=.001)
        x.zero_()
        y.zero_()
        depth=torch.arange(12)%3+1
        pred=m.answer(w,q,depth)
        torch.testing.assert_close(pred,v[depth-1,torch.arange(12)],atol=.0001,rtol=.0001)


def test_budgeted_acquisition_only_requests_uncertain_rows():
    from loops.workspace_bench import select, acquire
    logits=torch.tensor([[8.,9.,9.],[-5.,-4.,-3.],[-5.,6.,8.]])
    assert select(logits,.9).tolist()==[1,3,2]
    calls=[]
    def request(rows):
        calls.extend(rows.tolist())
        return torch.zeros(len(rows),2,4),torch.zeros(len(rows),2,4)
    m=Workspace()
    x,y,*_=episode(3,4,91,"mixed",False)
    w,_,count=m.induce(x,y)
    other,_,_,requested=acquire(m,x,y,(w,logits,count),request,.9)
    assert calls==[1] and requested.tolist()==[False,True,False]
    torch.testing.assert_close(other[[0,2]],w[[0,2]])


def test_two_sources_have_a_joint_candidate_and_no_self_supervision():
    from loops.workspace import candidates
    g=torch.Generator().manual_seed(7)
    a=torch.randn(8,16,8,2,generator=g)
    delta=a[:,:,0,0]+a[:,:,2,1]
    coeff,err,selector=candidates(a,delta.unsqueeze(-1))
    i=err[:,:,0].argmin(1)
    w=(coeff[torch.arange(8),i,:,0,None]*selector[i]).sum(1)
    pred=(a.flatten(2)*w[:,None]).sum(2)
    torch.testing.assert_close(pred,delta,atol=.002,rtol=.002)
    assert (w.abs()>.01).sum(1).eq(2).all()


def test_ablation_isolates_candidate_count_and_task_exposure():
    from loops.workspace_bench import ablation_batches
    a=ablation_batches(29,False,"cpu",steps=1)[0]
    b=ablation_batches(29,True,"cpu",steps=1)[0]
    torch.testing.assert_close(a[0],b[0])
    assert not torch.equal(a[1],b[1])
    torch.manual_seed(29)
    single=Workspace(single=True)
    torch.manual_seed(29)
    both=Workspace()
    for p,q in zip(single.parameters(),both.parameters(),strict=True):
        torch.testing.assert_close(p,q)
    assert single.selector.size(0)==8 and both.selector.size(0)==32


def test_uniform_allocation_preserves_exact_observation_budget():
    from loops.workspace_bench import uniform_counts
    for requests in range(8):
        counts = uniform_counts(7, requests, "cpu")
        assert counts.sum() == 7*4 + requests*12
        assert counts.max() - counts.min() <= 1
        assert 4 <= counts.min() <= counts.max() <= 16
