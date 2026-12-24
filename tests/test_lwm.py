import torch
from arithmetic.lwm import Workspace, digits, examples, score


def test_carry_and_split():
    x = torch.tensor([[99999999, 1], [29, 13], [0, 0]])
    assert digits(x.sum(1), 9).tolist() == [[0]*8+[1], [2,4]+[0]*7, [0]*9]
    train, test = examples(2048, 1), examples(2048, 2, test=True)
    assert not set(map(tuple,train.tolist())) & set(map(tuple,test.tolist()))
    assert torch.equal(test, examples(2048, 2, test=True))


def test_workspace_and_readout():
    x = examples(16, 3)
    for slots in (1, 8):
        model = Workspace(slots)
        z = model.encode(x)
        assert z.shape == (16, slots, 128)
        assert model.parallel(z).shape == model.serial(z).shape == (16, 9, 10)
        assert torch.equal(model.parallel(z), model.parallel(z.clone()))


def test_rank_prefixes():
    logits = torch.eye(10)[torch.tensor([[2,4,0]])]*5
    candidates = torch.tensor([[[3,4], [2,4], [2,5]]])
    assert score(logits, candidates).argmax(1).item() == 1


def test_paired_inputs_preserve_order():
    x = torch.tensor([[19, 3], [91, 3], [19, 3]])
    for slots in (1, 8):
        model = Workspace(slots, paired=True)
        z = model.encode(x)
        assert z.shape == (3, slots, 128)
        assert torch.allclose(z[0], z[2])
        assert not torch.allclose(z[0], z[1])


def test_schedule():
    from arithmetic.experiment import rate
    assert rate(1, 3500) == 0.003
    assert 0 < rate(3500,3500) < rate(1750,3500) < rate(1,3500)


def test_guidance_respects_shortlist():
    model = Workspace(8, paired=True)
    z = model.encode(examples(8, 321))
    p = model.parallel(z)
    base = model.serial(z)
    guided = model.serial(z, p)
    assert (guided.argmax(-1)[:, :1] == base[:, 0].topk(2).indices).any(1).all()


def test_long_carries():
    from arithmetic.critic import carry_cases
    x = carry_cases(256, 91)
    assert (x >= 0).all() and (x < 10**8).all()
    assert (x.sum(1) % 10**7 == 0).all()
    assert (x[:, 0] % 10 != 0).all()


def test_uncertain_digit_requests_more_work():
    from arithmetic.adaptive import uncertain
    logits = torch.eye(10)[torch.tensor([[2,3], [2,3]])]*20
    logits[1, 1] = 0
    assert uncertain(logits).tolist() == [False, True]
