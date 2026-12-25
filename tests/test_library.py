import torch
import pytest

from loops.library import Library, tasks, operators, recall
from loops.discovery import Discovery


def test_new_compositions_only_change_rule_order():
    rules = operators(32,101)
    x,y,q,t = tasks(rules,12,16,5,"seen")
    a,b,c,d = tasks(rules,12,16,5,"held")
    torch.testing.assert_close(x,a)
    torch.testing.assert_close(q,c)
    assert not torch.equal(y,b) and not torch.equal(t,d)
    assert not (x[:,:,None]==q[:,None]).all(-1).any()


@pytest.mark.parametrize("kind",["compact","shared","expand"])
def test_library_executes_frozen_graph_without_examples(kind):
    torch.manual_seed(29)
    x,y,q,t = tasks(operators(32,10),8,16,11,"held")
    m = Library(kind)
    z = m.create(x,y)
    pred = m.apply_program(z,q)
    assert pred.shape==(3,8,32,4)
    pred[-1].sub(t).square().mean().backward()
    assert m.route[0].weight.grad.norm()>0
    if kind=="expand":
        assert m.generate[-1].weight.grad.norm()>0
    x.zero_()
    y.zero_()
    torch.testing.assert_close(m.apply_program(z,q[:,:3]),pred[:,:,:3],atol=.001,rtol=.001)


def test_recall_infers_relabelled_composition():
    torch.manual_seed(17)
    m = Library("shared")
    bank = torch.randn(4,12)*.15
    x = torch.randn(8,24,4)
    y = x.clone()
    for i,j,k in [(2,1,3),(1,0,1),(0,3,2)]:
        y[:,:,j] += (m.basis(y[:,:,i,None])*bank[k]).sum(-1)
    w = recall(m,bank,x,y)
    torch.testing.assert_close(m.execute(w,x,3)[-1],y,atol=.0001,rtol=.0001)


def test_generalized_discovery_preserves_two_feature_fit():
    torch.manual_seed(29)
    m = Discovery()
    x,y,_,_ = tasks(operators(16,23),4,8,12,"seen")
    w = m.induce(x,y)
    assert w.shape==(4,16,4)
    torch.testing.assert_close(w,m.infer(x,y,m.basis(torch.cat((x,y),2).unsqueeze(-1))))


def test_matched_graph_controls_and_reuse():
    from loops.library_bench import Predictor, budget
    torch.manual_seed(29)
    x,y,q,t = tasks(operators(32,23),4,24,71,"held")
    for kind in ("transformer","perceiver","mlp"):
        assert abs(budget(kind)/budget("expand")-1)<.1
        m = Predictor(kind)
        z = m.create(x,y)
        out = m.apply_program(z,q)[-1]
        assert out.shape==t.shape
        torch.testing.assert_close(out,m.apply_program(m.create(x.flip(1),y.flip(1)),q)[-1],atol=.0001,rtol=.0001)


def test_bank_routing_checks_only_observed_pairs():
    from loops.library_bench import with_memory
    torch.manual_seed(29)
    m = Library("expand").eval()
    x,y,q,_ = tasks(operators(32,10),4,24,11,"held")
    y[0] = x[0]
    bank = torch.zeros(4,12)
    out,hit = with_memory(m,bank,x,y,q)
    assert hit.tolist()==[True,False,False,False]
    torch.testing.assert_close(out[0],q[0])
    fresh = m.apply_program(m.create(x[1:],y[1:]),q[1:])[-1]
    torch.testing.assert_close(out[1:],fresh,atol=.0001,rtol=.0001)
