import torch
import pytest
from loops.tournament import Reader, KINDS, costs


@pytest.mark.parametrize("kind",KINDS)
def test_reader_handles_two_streams_and_independent_heads(kind):
    torch.manual_seed(17)
    m = Reader(kind,[6,9],[4,10])
    a,b = torch.randn(7,32,6),torch.randn(7,32,9)
    z = m([a,b])
    assert z.shape==(7,14)
    z.square().mean().backward()
    assert all(v.weight.grad.norm()>0 for v in m.inputs)
    m.eval()
    torch.testing.assert_close(m([a,b])[:2],m([a[:2],b[:2]]),atol=.0001,rtol=.0001)
    assert not torch.equal(m([a,b]),m([a,b.roll(1,0)]))


def test_matmul_budget_and_text():
    budget = [costs(k) for k in KINDS]
    assert max(budget)<min(budget)*1.1
    assert Reader("operator",[0],[4])([torch.ones(5,48,dtype=torch.long)]).shape==(5,4)


def test_reversal_and_mismatched_sound_interventions():
    from loops.tournament import perturb
    a = torch.arange(24).reshape(4,3,2)
    b = a+30
    v,s = perturb([a,b],"reverse_video")
    torch.testing.assert_close(v,a.flip(1))
    torch.testing.assert_close(s,b)
    v,s = perturb([a,b],"mute")
    assert s.count_nonzero()==0
    torch.testing.assert_close(v,a)
    with pytest.raises(ValueError):
        perturb([a,b],"unknown")


def test_synchronized_streams_preserve_distinct_time_bins():
    torch.manual_seed(29)
    a = torch.zeros(2,32,1)
    a[0,:4] = 1
    a[1,4:8] = 1
    b = torch.zeros_like(a)
    m = Reader("mlp",[1,1],[4])
    old = m([a,b])
    torch.testing.assert_close(old[0],old[1])
    synced = Reader("mlp",[1,1],[4],aligned=True)
    synced.load_state_dict(m.state_dict())
    out = synced([a,b])
    assert not torch.allclose(out[0],out[1])
