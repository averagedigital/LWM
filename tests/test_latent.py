import pytest
import torch

from latent.data import split
from latent.workspace import Slots, compress


def record(i, text, **kwargs):
    return dict(message_id=i, role="prompter", text=text, lang="ru", review_result=True,
                deleted=False, synthetic=False, **kwargs)


def pair(i, text, answer):
    a = record(i+1000, answer, parent_id=i, rank=0)
    a["role"] = "assistant"
    return [record(i, text), a]


def test_pairs_quality_grouping_and_reproducibility():
    rows = sum((pair(i, f"Вопрос {i}", f"Ответ {i}") for i in range(100)), [])
    extra = pair(201, " ВОПРОС   2 ", "Ещё") + pair(202, "Новый", "Ответ 5")
    for n, (key, value) in enumerate([("synthetic", True), ("deleted", True), ("rank", 1),
                                       ("review_result", None), ("labels", {"pii": {"value": 1}})]):
        p = pair(301+n, f"Скрытый {n}", f"Плохой {n}")
        p[1][key] = value
        extra.extend(p)
    train, test = split(rows+extra)
    assert (train, test) == split(rows+extra)
    assert train and test and len(train)+len(test) == 100
    assert not set(dict(train)) & set(dict(test))
    assert not any(a.startswith("Плохой") for _, a in train+test)


def test_fixed_slots_conditioning_and_gradient():
    torch.manual_seed(5)
    net = Slots(24, width=16)
    for n in (7, 57, 123):
        h = torch.randn(n, 24)
        w = net(h, 3)
        assert w.shape == (16, n)
        torch.testing.assert_close(w.sum(-1), torch.ones(16))
        assert not torch.allclose(net(-h, 3), w)
        assert not torch.allclose(net(h, 1), w)
        w.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    with pytest.raises(ValueError):
        net(torch.empty(0, 24), 1)


def test_only_constant_prefix_survives():
    kv = torch.arange(20.).view(1, 2, 5, 2)
    result = compress(kv, torch.tensor([[.25, .75, 0.]]))
    assert result.shape == (1, 2, 3, 2)
    torch.testing.assert_close(result[:, :, :2], kv[:, :, :2])
    torch.testing.assert_close(result[:, :, 2], .25*kv[:, :, 2]+.75*kv[:, :, 3])


def test_fixed_prior_and_slot_map_are_distinct():
    from latent.workspace import prior
    torch.manual_seed(7)
    h = torch.randn(55, 24)
    assert torch.equal(prior(h), prior(-h))
    assert not torch.allclose(Slots(24, width=16)(h, 3), prior(h).softmax(-1))
    with pytest.raises(ValueError):
        compress(torch.zeros(1, 2, 4, 8), torch.zeros(16, 5))


def test_numeric_anchors_use_distinct_ordered_slots_without_extra_capacity():
    from latent.workspace import anchor
    w = torch.full((4, 20), .05)
    protected = anchor(w, [8, 9, 10])
    assert protected.shape == w.shape
    assert protected[protected.max(1).values == 1].argmax(1).tolist() == [8, 9, 10]
    assert (protected == w).all(1).sum() == 1
    torch.testing.assert_close(anchor(w, []), w)
    with pytest.raises(ValueError):
        anchor(w, [1, 2, 3, 4, 5])


def test_scratch_decoder_has_no_future_or_padding_leak():
    from latent.scratch import Writer
    torch.manual_seed(7)
    model = Writer(40, width=16).eval()
    x = torch.tensor([[2, 4, 5]])
    y = torch.tensor([[1, 7, 9]])
    z = model(x, y)
    assert z.shape == (1, 3, 40)
    torch.testing.assert_close(z[:, :2], model(x, torch.tensor([[1, 7, 10]]))[:, :2])
    torch.testing.assert_close(z, model(torch.tensor([[2, 4, 5, 0, 0]]), y))
    assert not torch.allclose(z, model(torch.tensor([[2, 4, 8]]), y))
    z.square().mean().backward()
    assert model.slots.grad.abs().sum() > 0
