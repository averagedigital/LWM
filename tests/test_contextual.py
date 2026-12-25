import pytest
import torch

from loops.contextual import windows, extract


def test_window_targets_and_offsets_are_local_to_each_paragraph():
    ids = [[8, 2, 3], [3, 5, 6]]
    assert windows(ids, [[2, 3], [3, 5], [3, 3]]) == [(1, 2), (3, 4)]
    assert windows(ids, [[9]]) == []
    # The best unconstrained span crosses a paragraph boundary.
    starts = torch.tensor([0., 8., 1., 1., 0., 0.])
    ends = torch.tensor([0., 0., 7., 9., 0., 0.])
    offsets = [(0, 1), (2, 5), (6, 10), (0, 5), (6, 7), (8, 9)]
    assert extract(starts, ends, [3, 3], offsets, ["A New York", "Paris a b"]) == "New York"


def test_pack_keeps_questions_separate_and_excludes_unmatched_only_from_loss():
    from loops.context_reader import prepare, loss
    states = torch.randn(256+300, 384)
    rows = [dict(lengths=[256], spans=[]), dict(lengths=[200, 100], spans=[(0, 0)])]
    x = prepare(states, rows)
    assert x["blocks"].shape == (2, 128, 384)
    torch.testing.assert_close(x["blocks"][0, 0], states[:2].mean(0))
    good = torch.zeros(len(states), 2)
    good[256] = 12
    assert loss(good, x) < .01
    good[0] = 30
    assert loss(good, x) < .01
    with pytest.raises(ValueError):
        prepare(states[:-1], rows)


@pytest.mark.parametrize("kind", ["base", "mlp", "transformer", "fixed", "dynamic", "stop", "active"])
def test_frozen_reader_uses_same_decoder_and_no_gold_at_prediction(kind):
    from loops.context_reader import prepare, Model
    torch.manual_seed(29)
    h = torch.randn(700, 384)
    rows = [dict(lengths=[350], spans=[(0, 1)])]*2
    m = Model(kind).eval()
    z, depth = m(prepare(h, rows))
    other, _ = m(prepare(h[:350], [dict(lengths=[350], spans=[])]))
    assert z.shape == (700, 2) and torch.isfinite(z).all()
    torch.testing.assert_close(z[:350], other, atol=1e-5, rtol=1e-5)
    assert depth.shape == (2,)
    if kind in ("fixed", "dynamic"):
        assert depth.tolist() == [4, 4]
    z.square().mean().backward()
    assert m.head.weight.grad.abs().sum() > 0


def test_split_excludes_repeated_questions_and_ids():
    from loops.context_reader import excluded
    rows = [dict(id="A", question="Who left?"), dict(id="B", question="Where?"),
            dict(id="A", question="Different text"), dict(id="D", question=" who LEFT? ")]
    assert excluded(rows, 2) == {0}


def test_streamed_cache_excludes_padding_and_answer_head():
    from loops.contextual import encode

    class Tokens:
        def __call__(self, questions, docs, **options):
            return dict(input_ids=[[1, 2, 3, 10, 4], [1, 2, 3, 11, 12, 4]],
                        token_type_ids=[[0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1]],
                        overflow_to_sample_mapping=[0, 1],
                        offset_mapping=[[(0, 0)]*5, [(0, 0)]*6])

    class Encoder:
        def __call__(self, input_ids, token_type_ids, attention_mask):
            from types import SimpleNamespace
            return SimpleNamespace(last_hidden_state=input_ids.float()[..., None])

    rows = [dict(question="a", paragraphs=[dict(title="", paragraph_text="something")])]*2
    states, parts, _ = encode(rows, Tokens(), Encoder(), "cpu")
    assert states[:, 0].tolist() == [10, 11, 12]
    assert [part[0][1] for part in parts] == [[10], [11, 12]]


def test_response_includes_nonextractable_examples_and_no_target_data():
    from loops.context_reader import predictions
    meta = [dict(lengths=[2], spans=[], texts=["New York"], offsets=[(0, 3), (4, 8)],
                 name="a", gold=["Boston"]),
            dict(lengths=[1], spans=[(0, 0)], texts=["Rome"], offsets=[(0, 4)], name="b", gold=["Rome"])]
    scores = torch.tensor([[10., 0.], [0., 10.], [5., 5.]])
    results = predictions(scores, torch.tensor([2., 4.]), meta)
    assert results == [["a", "New York", 0, 0, 2], ["b", "Rome", 1, 1, 4]]
    with pytest.raises(ValueError):
        predictions(scores*torch.nan, torch.ones(2), meta)


def test_training_arms_share_projection_and_head_and_have_finite_gradients():
    from loops.context_reader import prepare, loss, Model, MODES
    x = prepare(torch.randn(512, 384), [dict(lengths=[256], spans=[(1, 2)])]*2)
    for mode in MODES:
        torch.manual_seed(17)
        m = Model(mode)
        if mode == "base":
            reference = m
        torch.testing.assert_close(m.project.weight, reference.project.weight)
        torch.testing.assert_close(m.head.weight, reference.head.weight)
        value = loss(m(x)[0], x)
        value.backward()
        assert torch.isfinite(value) and torch.isfinite(m.head.weight.grad).all()


def test_length_sorted_chunks_restore_source_order():
    from loops.contextual import chunks, contextualize
    class Encoder:
        def __call__(self, input_ids, token_type_ids, attention_mask):
            from types import SimpleNamespace
            return SimpleNamespace(last_hidden_state=input_ids.float()[..., None])
    ids = [[1, 2, 3, 10, 11, 12, 4], [1, 2, 3, 9, 4]]*50
    kinds = [[0, 0, 0]+[1]*(len(seq)-3) for seq in ids]
    packed = chunks(ids, kinds)
    states = contextualize(packed, Encoder(), "cpu")
    assert states[:, 0].tolist() == [10, 11, 12, 9]*50


def test_control_replaces_only_the_question_before_encoding():
    from loops.contextual import swap_questions
    rows = [dict(question=q, id=i, paragraphs=[i], answer=q) for i, q in enumerate("abcd")]
    changed = swap_questions(rows)
    assert sorted(r["question"] for r in changed) == list("abcd")
    for a, b in zip(rows, changed, strict=True):
        assert a["question"] != b["question"]
        assert dict(b, question=a["question"]) == a
    with pytest.raises(ValueError):
        swap_questions(rows[:1])


def test_forced_reads_control_depth_without_changing_decoder():
    from loops.context_reader import prepare, Model
    torch.manual_seed(17)
    x = prepare(torch.randn(256, 384), [dict(lengths=[256], spans=[])])
    model = Model("active").eval()
    logits, depth = model(x)
    forced, used = model(x, rounds=int(depth.item()))
    torch.testing.assert_close(forced, logits)
    assert used.item() == depth.item()
    for n in range(5):
        out, used = model(x, rounds=n)
        assert used.item() == n
        assert torch.isfinite(out).all()
        if n == 0:
            control = Model("base")
            control.load_state_dict({k: v for k, v in model.state_dict().items()
                                     if k in control.state_dict()})
            torch.testing.assert_close(control(x)[0], out)
    with pytest.raises(ValueError):
        model(x, rounds=5)


def test_unlabeled_batch_cannot_silently_change_the_training_budget():
    from loops.context_reader import prepare, loss
    x = prepare(torch.randn(256, 384), [dict(lengths=[256], spans=[])])
    with pytest.raises(ValueError, match="no labeled"):
        loss(torch.zeros(256, 2), x)


@pytest.mark.parametrize("kind", ["mlp", "transformer", "fixed", "dynamic", "stop", "active"])
def test_normalized_context_resists_positive_rescaling(kind):
    from loops.context_reader import prepare, Model
    torch.manual_seed(29)
    x = prepare(torch.randn(256, 384), [dict(lengths=[256], spans=[])])
    m = Model(kind, normalize=True).eval()
    with torch.no_grad():
        reference = m(x)[0]
        m.mix.weight.mul_(1000)
        m.mix.bias.mul_(1000)
        scaled = m(x)[0]
    torch.testing.assert_close(reference, scaled, atol=0.001, rtol=0.001)


@pytest.mark.parametrize("kind,reference,n", [
    ("mlp2", "mlp", 2), ("mlp4", "mlp", 4),
    ("dynamic1", "dynamic", 1), ("dynamic2", "dynamic", 2),
])
def test_depth_controls_share_weights_and_match_first_read(kind, reference, n):
    from loops.context_reader import prepare, Model, loss
    torch.manual_seed(17)
    x = prepare(torch.randn(512, 384), [dict(lengths=[256], spans=[(1, 2)])]*2)
    model = Model(kind, normalize=True).eval()
    other = Model(reference, normalize=True).eval()
    other.load_state_dict(model.state_dict(), strict=True)
    first = other(x, 1 if reference == "dynamic" else None)[0]
    torch.testing.assert_close(model(x, 1)[0], first)
    out, depth = model(x)
    assert depth.tolist() == [n, n]
    torch.testing.assert_close(model(x, n)[0], out)
    if n > 1:
        assert not torch.allclose(out, first)
    model.train()
    value = loss(model(x)[0], x)
    value.backward()
    assert model.mix.weight.grad.norm() > 0
