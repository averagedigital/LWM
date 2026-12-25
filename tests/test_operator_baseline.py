import pytest
import torch

from loops.workspace import Workspace, episode


def test_remember_query_and_restore(tmp_path):
    from baseline.operators import Memory, load
    torch.manual_seed(29)
    model = Workspace().eval()
    memory = Memory(model)
    x,y,q,_ = episode(1,8,7,"chain",True)
    with torch.no_grad():
        plan = model.induce(x,y)[0]
        expected = model.execute(plan,q)[-1,0]
    memory.remember("A",x[0],y[0],threshold=1.)
    with pytest.raises(KeyError):
        memory.recall("missing",q[0])
    path = tmp_path/"memory.pt"
    memory.save(path)
    restored = load(path)
    torch.testing.assert_close(restored.recall("A",q[0]),expected)
    with pytest.raises(ValueError):
        restored.remember("A",x[0],y[0])
    with pytest.raises(ValueError):
        restored.recall("A",torch.full((3,4),float("nan")))


def test_memory_identifies_tasks_by_examples_and_requests_once():
    from baseline.operators import Memory
    torch.manual_seed(17)
    m = Memory(Workspace().eval())
    x,y,q,t=episode(2,16,14,"chain",True)
    for i in range(2):
        calls=[]
        def more():
            calls.append(i)
            return x[i,4:],y[i,4:]
        m.remember(str(i),x[i,:4],y[i,:4],threshold=1.,request=more)
        assert calls==[i]
    observed=m.recall("1",q[1,:3])
    assert m.identify(q[1,:3],observed)=="1"
    with pytest.raises(ValueError):
        m.remember("broken",x[0,:1],y[0,:1])


def test_control_checkpoint_and_memory_use_same_processor(tmp_path):
    from baseline.operators import from_checkpoint,load
    path = tmp_path/"control.pt"
    torch.save(Workspace("transformer").state_dict(),path)
    bank = from_checkpoint(path,kind="transformer")
    x,y,q,_ = episode(1,8,18,"fork",True)
    bank.remember("A",x[0],y[0])
    bank.save(tmp_path/"bank.pt")
    restored = load(tmp_path/"bank.pt")
    torch.testing.assert_close(bank.recall("A",q[0]),restored.recall("A",q[0]))
