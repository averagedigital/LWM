import pytest
import torch

from v3.data import TASKS, batch
from v3.models import Workspace


def test_graph_truth_and_depth():
    for task in range(len(TASKS)):
        x, trace, query = batch(24, 8, 91, task)
        assert x.shape[:2] == (24, 18)
        assert torch.equal(x, batch(24, 8, 91, task)[0])
        assert not torch.equal(x, batch(24, 8, 92, task)[0])
        assert (trace[-1] < 2).all()
        for b, graph in enumerate(x):
            keys, left, right = graph[:, :96].split(32, -1)
            index = {tuple(key.tolist()): i for i, key in enumerate(keys)}
            assert len(index) == len(keys)
            values = []
            for t in range(9):
                current = []
                for i, op in enumerate(graph[:, 96:].argmax(1).tolist()):
                    if op < 2:
                        current.append(op)
                        continue
                    a, c = [values[index[tuple(k.tolist())]] if t else 2
                            for k in (left[i], right[i])]
                    current.append(2 if a == 2 or c == 2 else [a, 1-a, a^c, a&c, a|c][op-2])
                values = current
                assert trace[t, b].tolist() == values
            assert trace[-2, b, query[b]] == 2


def test_workspace_permutation_and_gradients():
    x, trace, _ = batch(8, 3, 92)
    net = Workspace()
    logits, _ = net(x, 3)
    assert logits.shape == (*trace.shape, 3)
    assert torch.allclose(net(x.flip(1), 3)[0].flip(2), logits, atol=1e-5)
    torch.nn.functional.cross_entropy(logits.flatten(0, 2), trace.flatten()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_invalid_depth():
    with pytest.raises(ValueError):
        batch(1, 0, 1)


def test_compact_inference_matches_masked_updates():
    x, _, _ = batch(8, 4, 67)
    net = Workspace(anchored=True).eval()
    with torch.inference_mode():
        dense, work = net(x, 4)
        net.compact = True
        compact, sparse_work = net(x, 4)
    torch.testing.assert_close(work, sparse_work)
    torch.testing.assert_close(dense, compact, atol=1e-5, rtol=1e-5)


def test_addressed_transformer_cannot_see_unrelated_keys():
    from v3.models import Baseline
    x, _, _ = batch(2, 4, 7)
    model = Baseline("addressed").eval()
    with torch.inference_mode():
        out = model(x, 4)[0]
        changed = x.clone()
        changed[..., :96] *= -1
        torch.testing.assert_close(out, model(changed, 4)[0])
    assert torch.isfinite(out).all()


def test_irregular_graphs_have_variable_depth_and_correct_values():
    from v3.data import irregular
    x, y, q, lengths = irregular(32, 24, 705)
    assert lengths.unique().numel() > 1
    assert (lengths < 24).all()
    for b in range(len(x)):
        keys, left, right = x[b, :, :96].chunk(3, -1)

        def solve(i):
            op = x[b, i, 96:].argmax().item()
            if op < 2:
                return op, 0
            a, da = solve((keys @ left[i]).argmax().item())
            c, dc = solve((keys @ right[i]).argmax().item())
            return [a, 1-a, a^c, a&c, a|c][op-2], max(da, dc) + 1

        assert solve(q[b]) == (y[b, q[b]], lengths[b])


def test_compute_count():
    from v3.benchmark import matmul_flops
    assert 0 < matmul_flops("anchored-compact", 8, 4) < matmul_flops("anchored-fixed", 8, 8)


def test_skips_allow_one_input_to_arrive_early():
    x, y, _ = batch(32, 8, 61, task=2, skips=True)
    ids, left, right = x[..., :96].chunk(3, -1)
    a, b = [(key @ ids.transpose(1, 2)).argmax(-1) for key in (left, right)]
    ready = (y != 2).int().argmax(0)
    da, db = ready.gather(1, a), ready.gather(1, b)
    assert (da < db).any() and (db < da).any()
    assert torch.equal(ready[ready > 0], (torch.maximum(da, db) + 1)[ready > 0])
