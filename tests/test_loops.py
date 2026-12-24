import pytest
import torch

from loops.models import build
from v3.data import batch
from v4.train import objective


@pytest.mark.parametrize("kind", ["v4", "loop", "hybrid", "dynamic"])
def test_shared_rounds_and_reordering(kind):
    torch.manual_seed(12)
    model = build(kind)
    x, q, y = batch(3, 3, 9, skips=True, answer_only=True)
    count = sum(p.numel() for p in model.parameters())
    assert 990000 < count < 1100000
    z = list(model.iterate(x, 3))
    assert len(z) == 4 and z[-1][0].shape == (3, 8, 3)
    objective(z[-1][0], q, y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        other = list(model.iterate(x.flip(1), 5))
    assert count == sum(p.numel() for p in model.parameters())
    torch.testing.assert_close(other[3][0].flip(1), z[3][0], atol=1e-4, rtol=1e-4)


def test_routing_depends_on_current_messages():
    torch.manual_seed(23)
    net = build("dynamic")
    x = batch(2, 4, 8)[0]
    p = torch.zeros(2, 10, 3)
    q = p.clone()
    q[:, 0, 0] = 1
    assert not torch.equal(net.routes(x, p), net.routes(x, q))


def test_controller_uses_sparse_frontiers_and_terminates():
    from loops.controller import teach
    torch.manual_seed(12)
    net = build("controller")
    teach(net)
    x = batch(3, 5, 33)[0]
    with torch.no_grad():
        out, active, edges = net.execute(x, 12)
    assert out.shape == (3, 12, 3)
    assert 1 <= len(active) <= 12
    assert torch.stack(active).sum(0).max() <= 1
    assert edges.shape == (3, 12, 2)
    assert ((edges >= 0) & (edges < 12)).all()


def test_budget_and_exact_reference():
    from loops.evaluate import budget, cost, score
    for name in ("v4", "hybrid", "dynamic", "loop"):
        r = budget(name, 64)
        assert cost(name, 64, r) <= cost("v4", 64, 64) < cost(name, 64, r+1)
    y = torch.tensor([[0, 1], [1, 0]])
    assert score(torch.tensor([[0, 1], [0, 0]]), y, torch.tensor([1, 1])) == (2, 1, 3)


def test_controlled_chain():
    from loops.controller import teach
    torch.manual_seed(17)
    model = build("controller")
    teach(model)
    x = batch(2, 4, 17, task=0)[0]
    with torch.no_grad():
        _, masks, _ = model.execute(x, 12)
    assert len(masks) == 5
    assert torch.stack(masks).sum(0).eq(1).all()
    assert torch.stack(masks).sum(-1).eq(2).all()


def test_recheck_only_roots():
    from loops.controller import teach
    torch.manual_seed(17)
    net = build("controller")
    teach(net)
    x = batch(2, 4, 17, task=0)[0]
    _, masks, _ = net.execute(x, 12, verify=True)
    assert torch.equal(torch.stack(masks).sum(0), 1 + (x[..., 96:].argmax(-1) < 2))


def test_query_policy_prunes_unrelated_lane_and_stops():
    from loops.policy import Policy
    torch.manual_seed(17)
    net = Policy()
    net.fit()
    x, _, q = batch(4, 5, 23, task=0)
    out, stats = net.execute(x, q)
    assert out.shape == (4, 3) and out.isfinite().all()
    assert stats["selected"].tolist() == [6]*4
    assert stats["peak"].tolist() == [1]*4
    assert stats["rounds"].tolist() == [7]*4
    with pytest.raises(RuntimeError, match="budget"):
        net.execute(x, q, limit=2)


def test_policy_depends_on_query():
    from loops.policy import Policy
    torch.manual_seed(17)
    net = Policy()
    net.fit()
    x = batch(1, 3, 98, task=0)[0]
    q = x[0, :, 96:].argmax(-1).argmin().view(1)
    _, stats = net.execute(x, q)
    assert stats["selected"].item() == 1
    assert stats["rounds"].item() == 2


def test_unread_references_cannot_change_policy_output():
    from loops.policy import Policy
    torch.manual_seed(17)
    net = Policy()
    net.fit()
    x, q, _ = batch(8, 3, 10, task=0, answer_only=True)
    altered = x.clone()
    altered[..., 64:96] = x[..., :32].roll(1, 1)
    constants = x[..., 96:].argmax(-1) < 2
    altered[..., 32:64][constants] = x[..., :32][constants]
    torch.testing.assert_close(net.execute(x, q)[0], net.execute(altered, q)[0])
