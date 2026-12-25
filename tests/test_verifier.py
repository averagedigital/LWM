import json

import pytest
import torch


def test_replay_cache_keeps_original_training_text(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sys
    from loops.contextual import cache

    class Tokenizer:
        is_fast = do_lower_case = True
        unk_token_id = 99

        def __call__(self, questions, docs=None, **options):
            if docs is None:
                return {"input_ids": [[7]]}
            return dict(input_ids=[[1, 2, 3, 7, 4]], token_type_ids=[[0, 0, 0, 1, 1]],
                        overflow_to_sample_mapping=[0], offset_mapping=[[(0, 0)]*3+[(2, 6), (0, 0)]])

    factory = SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    for split in ("train", "dev"):
        row = dict(id=split, question=split, answer="Rome", answer_aliases=[],
                   paragraphs=[dict(title="A", paragraph_text="Rome")])
        (tmp_path/f"musique_ans_v1.0_{split}.jsonl").write_text(json.dumps(row))
    cache(tmp_path, tmp_path, tmp_path/"cache", replay=True)
    _, (row,) = torch.load(tmp_path/"cache/train-0000.pt", weights_only=True)
    assert row["texts"] == ["A\nRome"] and row["gold"] == ["Rome"]
    assert row["offsets"].tolist() == [[2, 6]]


@pytest.mark.parametrize("kind", ["stop", "dynamic"])
def test_single_trace_matches_forced_reads_without_labels(kind):
    from loops.context_reader import prepare, Model
    torch.manual_seed(17)
    m = Model(kind, True).eval()
    x = prepare(torch.randn(512, 384), [dict(lengths=[256], spans=[])]*2)
    single = [m(x, i)[0] for i in range(1, 5)]
    trace = m.trace(x)
    assert len(trace) == 4
    for (scores, center), expected in zip(trace, single, strict=True):
        torch.testing.assert_close(scores, expected)
        assert center.shape == (2, 64)
        assert not scores.requires_grad


def test_span_features_respect_boundaries_ties_and_batch_order():
    from loops.verifier import candidates
    from loops.context_reader import prepare
    meta = [dict(lengths=[2, 2], spans=[], offsets=torch.tensor([[0, 1], [2, 3]]*2),
                 texts=["a b", "c d"]), dict(lengths=[2], spans=[],
                 offsets=torch.tensor([[0, 1], [2, 3]]), texts=["e f"])]
    x = prepare(torch.randn(6, 384), meta)
    logits = torch.tensor([[0., 0.], [8., 7.], [1., 10.], [0., 0.], [1., 1.], [1., 1.]])
    features, texts = candidates([(logits, torch.ones(2, 64))]*4, x, meta)
    assert texts == [["b"]*4, ["e"]*4]
    assert features.shape[:2] == (2, 4)
    assert torch.isfinite(features).all()
    assert features[1, 0, 0].item() == pytest.approx(-1.386294)
    assert features[0, 0, 1] == 4


def test_revision_uses_incumbent_and_cannot_see_future_or_targets():
    from loops.revisions import select

    def compare(candidate, incumbent):
        return candidate[..., 0]-incumbent[..., 0]

    x = torch.tensor([[[3.], [1.], [2.], [4.]], [[1.], [5.], [3.], [3.]]])
    texts = [["a", "b", "c", "d"], ["q", "q", "r", "s"]]
    result = select(compare, x, texts, 0)
    assert result.tolist() == [[0, 0, 0, 3], [0, 0, 2, 2]]
    for t in range(1, 5):
        assert torch.equal(select(compare, x[:, :t], [r[:t] for r in texts], 0), result[:, :t])
    assert torch.equal(select(compare, x.flip(0), texts[::-1], 0), result.flip(0))
    assert not select(compare, x, texts, 10).any()


def test_pair_scores_are_antisymmetric_and_learn_signed_gain():
    from loops.revisions import fit
    torch.manual_seed(17)
    x = torch.randn(256, 4, 8)
    y = torch.sigmoid(x[..., 0])
    model = fit(x, y, 17, 15)
    a, b = torch.randn(2, 128, 8)
    score = model(a, b)
    torch.testing.assert_close(score, -model(b, a))
    assert (score.sign() == (a[:, 0]-b[:, 0]).sign()).float().mean() > .8


def test_repeated_questions_share_fold():
    from loops.revisions import folds
    f = folds(["a", "b", "c", " A ", " C", "b"])
    assert f[0] == f[3] and f[1] == f[5] and f[2] == f[4]
    assert set(f) == {0, 1, 2}


def test_policy_selection_uses_held_quality_and_preserves_early_ties():
    from loops.revisions import calibrate
    x = torch.tensor([[[0.], [.01], [.20], [.12]], [[0.], [.01], [.02], [.03]]])
    texts = [["a", "b", "c", "d"]]*2
    y = torch.tensor([[0., 0., 1., 0.], [1., 0., 0., 0.]])
    rule, threshold = calibrate(lambda a, b: (a-b).squeeze(-1), x, texts, y)
    assert rule == "round1"
    assert .03 <= threshold < .20


def test_incomplete_trace_rejected(tmp_path):
    from loops.revisions import load
    (tmp_path/"count.json").write_text("1")
    with pytest.raises(ValueError, match="incomplete"):
        load(tmp_path, ["17-stop"])
