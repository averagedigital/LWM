import pytest
import torch

from loops.real_operators import binary, fit_program, predict, make_solver, select


def test_binary_only():
    rows = [{"question":"Is it red?", "answer":"yes"},
            {"question":"Is it blue?", "answer":"no"},
            {"question":"What color?", "answer":"red"}]
    assert list(binary(rows)) == [("is","Is it red?",1),("is","Is it blue?",0)]


@pytest.mark.parametrize("kind", ["shared","transformer","dense"])
def test_reuse_and_intervention(kind):
    torch.manual_seed(17)
    m = make_solver(kind)
    x = torch.linspace(-1,1,16).reshape(1,16,1).expand(2,-1,3)
    y = torch.stack([x[0,:,0],-x[0,:,0]])
    w = fit_program(m,x,y)
    q = x[:,::3]
    assert torch.allclose(predict(m,w,q),y[:,::3],atol=.04)
    assert torch.allclose(predict(m,w.flip(0),q),-y[:,::3],atol=.04)


def test_select_per_task():
    scores = torch.tensor([[2.,1.,0.],[1.,2.,0.],[0.,1.,2.]])
    assert select(scores,torch.arange(9).reshape(3,3)).tolist()==[0,4,8]


def test_pools_are_disjoint_and_balanced():
    from loops.real_bench import pools, draw
    y = torch.tensor([0,1]*80)
    groups = torch.zeros_like(y)
    train,query = pools(groups,y,torch.arange(160)>=80,1)
    ids = draw(train,torch.zeros(5,dtype=torch.long),12)
    assert ids.max()<80 and query.min()>=80
    assert (y[ids].sum(1)==6).all()
    assert all(len(set(row.tolist()))==12 for row in ids)


def test_pairs_do_not_cross_scene_or_split():
    from loops.real_bench import pairs
    ids = torch.tensor([2,2,2,5,6,6])
    assert pairs(ids,torch.tensor([True,False,True,True,True,True])).tolist()==[[0,2],[4,5]]


def test_attention_router_composes_with_graph_solver():
    from loops.library import operators,tasks
    x,y,q,t = tasks(operators(4,17),2,12,123,"held")
    model = make_solver("transformer")
    out = model.apply_program(model.create(x,y),q)
    assert out.shape==(3,*t.shape)
    out[-1].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.route.parameters())


def test_controller_cannot_see_extra_labels_or_future_arguments():
    from loops.real_bench import candidates
    torch.manual_seed(29)
    m = make_solver("shared")
    x = torch.randn(4,24,3)
    y = torch.randn(4,24)
    q = torch.randn(4,6,3)
    bank = fit_program(m,x,y)
    info,p,idx = candidates(m,bank,x,y,q)
    different = y.clone()
    different[:,8:] *= -1
    other,r,j = candidates(m,bank,x,different,q)
    assert torch.equal(info,other) and torch.equal(idx,j)
    assert torch.equal(p[:,:2],r[:,:2])
    assert not torch.allclose(p[:,2],r[:,2])
    assert torch.equal(info,candidates(m,bank,x,y,-q)[0])
