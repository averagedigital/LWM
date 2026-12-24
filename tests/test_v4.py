import torch
from v3.data import batch
from v4.train import answer_batch, objective


def test_single_final_bit_matches_graph():
    x, query, y = answer_batch(80, 5, 612)
    full, trace, expected = batch(80, 5, 612, skips=True)
    assert torch.equal(full, x) and torch.equal(expected, query)
    assert y.shape == (80,)
    assert torch.equal(y, trace[-1, torch.arange(80), query])


def test_only_queried_output_receives_direct_gradient():
    logits = torch.randn(4, 6, 3, requires_grad=True)
    query = torch.tensor([2, 0, 5, 3])
    target = torch.tensor([1, 0, 1, 1])
    objective(logits, query, target).backward()
    assert torch.equal(logits.grad.abs().sum(-1) > 0, torch.arange(6) == query[:, None])


def test_address_challenge_hides_direct_matches():
    from v4.model import encode_references
    x, _, _ = answer_batch(80, 8, 654)
    changed = encode_references(x)
    torch.testing.assert_close(changed[..., :32], x[..., :32])
    torch.testing.assert_close(changed[..., 96:], x[..., 96:])
    torch.testing.assert_close(changed, encode_references(x))
    key = x[..., :32].transpose(1, 2)
    for start in (32, 64):
        expected = (x[..., start:start+32] @ key).argmax(-1)
        direct = (changed[..., start:start+32] @ key).argmax(-1)
        assert (expected == direct).float().mean() < .15


def test_stopping_uses_predictions_only():
    from v4.model import solve
    logits = torch.tensor([[[[0., 1.]], [[0., 1.]]],
                           [[[0., 1.]], [[1., 0.]]],
                           [[[0., 1.]], [[1., 0.]]]])
    pred, rounds = solve(logits)
    assert rounds.tolist() == [1, 2]
    assert pred.tolist() == [[1], [0]]
    _, rounds = solve(logits[:2])
    assert rounds.tolist() == [1, -1]


def test_dynamic_stop_and_exhaustion():
    from v4.model import solve
    def stream():
        yield torch.tensor([[[0., 1.]]])
        yield torch.tensor([[[1., 0.]]])
        yield torch.tensor([[[1., 0.]]])
        raise AssertionError("continued after convergence")
    pred, rounds = solve(stream())
    assert pred.tolist() == [[0]] and rounds.tolist() == [2]
    pred, rounds = solve(iter(torch.eye(2).reshape(2, 1, 1, 2)))
    assert rounds.item() == -1


def test_stream_matches_workspace():
    from v4.model import Routed, encode_references
    net = Routed().eval()
    x = encode_references(answer_batch(8, 4, 17)[0])
    with torch.inference_mode():
        history = net(x, 4)[0]
        torch.testing.assert_close(torch.stack([z for z, _ in net.iterate(x, 4)]), history)


def test_curriculum_only_changes_training_depth():
    from v4.train import train_depth
    assert [train_depth(i, 0) for i in range(8)] == list(range(1, 9))
    assert [train_depth(i, 3) for i in range(6)] == [1, 1, 1, 1, 2, 3]


def test_mixing_preserves_constant_references():
    from v4.model import Routed
    x = torch.randn(4, 8, 103)
    x[..., 32:96] = .125
    model = Routed(mixing=True)
    torch.testing.assert_close(model.decode_refs(x), x)


def test_hard_mapping_uses_learned_indices():
    from v4.model import Routed
    model = Routed(mixing=True).eval()
    model.hard = True
    x = torch.randn(4, 8, 103)
    with torch.no_grad():
        model.mix.copy_(torch.eye(32).flip(1))
        decoded = model.decode_refs(x)
    torch.testing.assert_close(decoded[..., 32:64], x[..., 32:64].flip(-1))
    torch.testing.assert_close(decoded[..., 64:96], x[..., 64:96].flip(-1))
