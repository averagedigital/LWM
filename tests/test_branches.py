import pytest
import torch

from loops.branches import N, Branches, examples, score


@pytest.mark.parametrize("stage", range(5, 11))
def test_replay_aliases_and_forks_from_visible_records(stage):
    start, pairs, quality, records, hidden, truth = examples(12, 8, stage, 29)
    assert torch.equal(truth, examples(12, 8, stage, 29)[-1])
    assert not torch.equal(pairs, examples(12, 8, stage, 30)[1])
    if stage >= 8:
        assert (quality == 4).sum(1).eq(1).all()
    assert hidden.any().item() == (stage >= 9)
    for i in range(len(start)):
        mapping = dict(pairs[i].tolist())
        assert len(set(mapping.values())) == len(mapping) == N
        live = set(start[i].nonzero().flatten().tolist())
        source = quality[i].argmax()
        for t, frame in enumerate(records):
            live = {dest for node in live for dest in frame[i, source, mapping[node]].tolist() if dest != N}
            assert live == set(truth[t, i].nonzero().flatten().tolist())
    if stage in (5, 6):
        assert (truth.sum(-1) == (1 if stage == 5 else 4)).all()
    if stage == 7:
        widths = truth.sum(-1)
        assert (widths[1:] > widths[:-1]).any() and (widths[1:] < widths[:-1]).any()


@pytest.mark.parametrize("kind", ["wide", "fixed", "dynamic"])
def test_hidden_values_cannot_affect_closed_reads_and_pair_order_does_not_matter(kind):
    torch.manual_seed(17)
    m = Branches(kind).eval()
    start, pairs, quality, records, hidden, truth = examples(5, 4, 9, 17)
    z = m(start, pairs, quality, records, hidden, "none")
    other = records.clone()
    other.masked_fill_(hidden[:, :, None, :, None], 0)
    y = m(start, pairs.flip(1), quality, other, hidden, "none")
    torch.testing.assert_close(z["logits"], y["logits"], atol=1e-5, rtol=1e-5)
    assert not z["requests"].any()
    open_read = m(start, pairs, quality, records, hidden, "all")
    assert torch.equal(open_read["requests"].bool(), hidden)
    assert open_read["logits"].shape == truth.shape
    if kind == "fixed":
        assert (z["slots"] == 2).all()
    assert not torch.allclose(open_read["logits"], z["logits"])


def test_wrong_intermediate_set_is_not_an_exact_path():
    batch = examples(4, 3, 7, 93)
    z = Branches("dynamic")(*batch[:-1])
    z["logits"] = batch[-1]*2-1
    z["logits"][0, 0, 0] *= -1
    metrics = score(z, batch[-1])
    assert metrics["exact"] == 1 and metrics["path"] == .75
    with pytest.raises(ValueError):
        examples(1, 0, 7, 11)


def test_real_query_pairs_are_evaluated_against_the_original_start():
    from loops.branches import groups, evaluate
    colors = torch.arange(4).repeat(3)
    batch = examples(12, 4, 10, 123, colors)
    assert torch.equal(batch[0], groups(colors))
    m = Branches("dynamic")
    metrics = evaluate(m, batch, groups((colors+1)%4))
    assert metrics["input"] == 0
    assert 0 <= metrics["exact"] <= 1
    assert metrics["width"] > 0
