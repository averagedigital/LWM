import pytest
import torch


def test_evidence_cache_matches_trace_order_and_excludes_labels():
    from loops.verifier import evidence_batch
    blocks = torch.randn(3, 128, 384)
    meta = [dict(name=name, gold=["answer"]) for name in "abc"]
    batch = evidence_batch(blocks, meta, [0, 2], ["a", "c"])
    torch.testing.assert_close(batch, blocks[[0, 2]])
    with pytest.raises(ValueError, match="order"):
        evidence_batch(blocks, meta, [0, 2], ["c", "a"])


def test_groups_join_transitive_aliases_and_repeated_questions():
    from loops.verifier_controls import components
    rows = [("a", ["New York", "NYC"]), ("b", [" nyc ", "Big Apple"]),
            ("c", ["BIG APPLE"]), (" A ", ["London"]), ("e", ["France"])]
    groups = components(rows)
    assert len(set(groups[:4])) == 1
    assert groups[-1] != groups[0]


def test_dynamics_remove_token_endpoints_and_preserve_slot_signals():
    from loops.verifier_controls import dynamics
    x = torch.randn(4, 4, 836)
    changed = x.clone()
    changed[..., 68:] += 100
    torch.testing.assert_close(dynamics(x), dynamics(changed))
    assert dynamics(x).shape == (4, 4, 68)
    assert torch.equal(dynamics(x), x[..., :68])


def test_reader_uses_own_memory_and_has_no_future_access():
    from loops.verifier_controls import Reader
    torch.manual_seed(17)
    x = torch.randn(3, 4, 836)
    blocks = torch.randn(3, 128, 384)
    m = Reader(x)
    out = m.read(x, blocks)
    assert out.shape == (3, 4, 20)
    torch.testing.assert_close(out[:, :2], m.read(x[:, :2], blocks))
    torch.testing.assert_close(out[1:], m.read(x[1:], blocks[1:]))
    assert not torch.allclose(out, m.read(x, blocks.roll(1, 0)))
    m.compare(out[:, 0], out[:, 1]).square().mean().backward()
    assert m.keys.weight.grad.norm() > 0


def test_partition_removes_entire_held_component_without_filtering_dev(tmp_path):
    import json
    from loops.verifier_controls import partition
    train = ["a", "b", "c", "d", "e"]
    for part, examples in [
        ("train", [("a", "Rome", ["Roma"]), ("b", "Roma", []), ("c", "Paris", []),
                   ("d", "Tokyo", []), ("e", "Berlin", []), ("held", "ROME", [])]),
        ("dev", [("v", "Other", ["Paris"]), ("w", "Lyon", [])]),
    ]:
        rows = [json.dumps(dict(id=i, question=i, answer=a, answer_aliases=aliases))
                for i, a, aliases in examples]
        (tmp_path/f"musique_ans_v1.0_{part}.jsonl").write_text("\n".join(rows))
    keep, random_rows, group, _, clean = partition(tmp_path, train, ["held"], ["v", "w"])
    assert keep == [2, 3, 4] and len(random_rows) == 3
    assert len(set(group)) == 3 and clean == [False, True]


def test_reader_cannot_compare_raw_candidates_without_memory():
    from loops.verifier_controls import Reader
    x = torch.randn(4, 4, 836)
    with pytest.raises(ValueError, match="memory"):
        Reader(x)(x[:, 0], x[:, 1])
