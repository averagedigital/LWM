import pytest
import torch

from loops.language import VOCAB, Reader, examples, parse


def test_paired_text_and_transfer():
    for style in ("train", "new"):
        data = examples(20, 4, 17, style)
        assert data == examples(20, 4, 17, style)
        for (a, y), (b, z) in zip(data[::2], data[1::2]):
            assert y != z and a.split(". ")[-1] == b.split(". ")[-1]
            assert sum(i != j for i, j in zip(a.split(". "), b.split(". "))) == 1
        assert len(set(data)) == 20
    assert {s for s, _ in data}.isdisjoint(s for s, _ in examples(20, 4, 17, "train"))


def test_parsed_links_and_question():
    ids, words, q = parse("Лампа 4 горит. Лампа 9 повторяет лампу 4. Горит ли лампа 9?")
    assert ids == [(4, 4), (9, 4)] and q == 1
    with pytest.raises(ValueError):
        parse("Лампа 4 горит. Горит ли лампа 8?")
    with pytest.raises(ValueError):
        parse("Лампа 4 повторяет лампу 7. Горит ли лампа 4?")


def test_reader_gradients():
    torch.manual_seed(7)
    model = Reader()
    texts, y = zip(*examples(6, 2, 1, "train"))
    out = model(texts, 2)
    assert out.shape == (6, 3)
    torch.nn.functional.cross_entropy(out, torch.tensor(y)).backward()
    assert model.words.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.core.parameters())


def test_direct_fact():
    for text, y in examples(12, 0, 3, "train"):
        facts = text.split(". ")
        number = facts[-1].split()[-1][:-1]
        assert f"Лампа {number} {'горит' if y else 'погасла'}" in facts


def test_question_selects_only_relevant_sentences():
    from loops.policy import Policy
    torch.manual_seed(17)
    net = Policy()
    net.fit()
    reader = Reader()
    with torch.no_grad():
        for i, word in enumerate(("погасла", "горит", "повторяет", "инвертирует")):
            reader.words.weight[VOCAB.index(word)+1, i] = 15
    x, q = reader.encode(["Лампа 0 горит. Лампа 1 погасла. Лампа 2 повторяет лампу 1. Горит ли лампа 2?"])
    _, stats = net.execute(x, q)
    assert stats["selected"].item() == 2


def test_arity_limits_possible_operations():
    reader = Reader(arity=True)
    x, _ = reader.encode(["Лампа 4 горит. Лампа 9 повторяет лампу 4. Горит ли лампа 9?"])
    assert x[0, 0, 98:].sum() == 0
    assert x[0, 1, 96:98].sum() == 0
