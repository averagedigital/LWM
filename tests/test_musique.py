import pytest
import torch

from loops.musique import Reader, encode, labels, pack, decode, metric, MODES


def item():
    return dict(question="Which city?", paragraphs=[
        dict(title="Town", paragraph_text="We passed New York.", is_supporting=True),
        dict(title="Other", paragraph_text="A new York office.")],
        answer="NYC", answer_aliases=["New York"], question_decomposition=[{"answer": "secret"}])


def test_raw_inputs_ignore_gold_and_recover_all_alias_spans():
    r = item()
    x = encode(r)
    spans = labels(x, r)
    assert len(spans) == 2
    r["paragraphs"][0]["is_supporting"] = False
    r.update(answer="ZZZZ", answer_aliases=[], question_decomposition=[])
    assert x == encode(r)
    assert not labels(x, r)
    assert metric("The NEW York!", ["NYC", "New York"]) == (1, 1)
    assert metric("New", ["New York"]) == (0, pytest.approx(2/3))
    assert metric("", ["York"]) == (0, 0)


def test_span_never_crosses_context_or_uses_padding():
    x = encode(item())
    q, words, group = pack([x])
    start = torch.zeros_like(words).float()
    end = start.clone()
    i, j = labels(x, item())[0]
    start[0, i], end[0, j] = 9, 9
    end[0, j+1] = 15
    assert decode(start, end, group, [x]) == ["New York"]


@pytest.mark.parametrize("kind", MODES)
def test_inference_without_labels_is_batch_independent(kind):
    torch.manual_seed(17)
    m = Reader(kind).eval()
    x = encode(item())
    y = encode(dict(question="How many more tokens are in this question?",
                    paragraphs=[dict(title="One", paragraph_text="filler "*40)]))
    with torch.no_grad():
        a = m(*pack([x]))
        b = m(*pack([x, y]))
    for left, right in zip(a, b):
        torch.testing.assert_close(left[0], right[0, :left.size(1)], atol=1e-5, rtol=1e-5)
    assert all(t.isfinite().any() for t in a)


def test_training_rewards_either_valid_occurrence():
    from loops.musique import span_loss
    spans = [[(0, 0), (2, 2)]]
    good = torch.tensor([[0., 0., 8.]])
    bad = torch.tensor([[0., 8., 0.]])
    assert span_loss((good, good), spans) < span_loss((bad, bad), spans)
    assert span_loss((good, good), spans) < span_loss((good, good.flip(1)), spans)


def test_reference_ignores_question_and_padding_when_extracting():
    from loops.qa_reference import select
    starts = torch.tensor([[100., 1., 2., 4., 101.], [100., 3., 1., 1., 101.]])
    ends = torch.tensor([[101., 1., 1., 5., 200.], [101., 2., 1., 1., 200.]])
    ids = torch.tensor([[False, True, True, True, False]]*2)
    assert select(starts, ends, ids) == (0, 3, 3)


def test_saved_reader_predicts_using_only_question_and_passages(tmp_path):
    from loops.musique import predict, restore
    torch.manual_seed(17)
    m = Reader("full").eval()
    file = tmp_path/"reader.pt"
    torch.save(m.state_dict(), file)
    row = item()
    raw = dict(question=row["question"], paragraphs=[
        {k:p[k] for k in ("title", "paragraph_text")} for p in row["paragraphs"]])
    text = predict(restore(file, "full"), raw)
    assert text and text == predict(m, row)
    assert any(text in p["title"]+"\n"+p["paragraph_text"] for p in raw["paragraphs"])


def test_component_controls_are_independent():
    from loops.qa_controls import variant
    m = Reader("full").eval()
    x = pack([encode(item())])
    before = m(*x)
    for name in ("links", "gate", "norm", "carry"):
        alt = variant(m, name)
        assert all(t.isfinite().all() for t in alt(*x))
    torch.testing.assert_close(m(*x), before)


def test_forced_fourth_round_matches_disabled_stop():
    torch.manual_seed(29)
    regular = Reader("full").eval()
    forced = Reader("full4").eval()
    forced.load_state_dict(regular.state_dict())
    x = pack([encode(item())])
    torch.testing.assert_close(forced(*x), regular(*x, ablate="stop"))
    assert not torch.allclose(forced(*x)[0], regular(*x, ablate="one")[0])
