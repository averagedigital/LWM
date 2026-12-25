import pytest
import torch

from loops.binding import Binder, draw, encode_order, relax


def test_color_oracle_changes_with_direction_order_and_palette():
    x = torch.zeros(2, 2, 28, 28)
    colors = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2]])
    frames, targets = draw(x, torch.tensor([0, 1]), colors, torch.Generator().manual_seed(7))
    assert frames.shape == (2, 9, 56, 60, 3)
    assert targets.tolist() == [[0, 2, 3, 1], [2, 0, 1, 3]]
    assert encode_order(["last", "first"]).tolist() == [1, 0]
    with pytest.raises(ValueError):
        encode_order(["unknown"])


def test_persistent_motion_speeds_up_and_oscillation_slows_down():
    delta = torch.ones(3, 32)
    first, state = relax(delta, None, 1)
    torch.testing.assert_close(first, delta)
    assert (relax(delta, state, 2)[0] > delta).all()
    assert (relax(-delta, state, 2)[0].abs() < delta).all()


@pytest.mark.parametrize("kind", ["mlp", "gru", "transition"])
def test_query_history_is_causal_and_invariant_to_object_order(kind):
    torch.manual_seed(17)
    m = Binder(kind, memory=True).eval()
    q, order = torch.rand(5, 8), torch.arange(5)%2
    tracks, marks = torch.randn(5, 2, 10), torch.randn(5, 4, 6)
    z, attention = m(q, order, tracks, marks, 4)
    assert z.shape == (5, 4, 4)
    torch.testing.assert_close(attention.sum(-1), torch.ones(5, 4, 2))
    other, _ = m(q, order, tracks.flip(1), marks.flip(1), 2)
    torch.testing.assert_close(z[:, :2], other, atol=1e-5, rtol=1e-5)
    z[:, -1].sum().backward()
    assert m.score.weight.grad.abs().sum() > 0


def test_clip_score_requires_all_four_and_reveal_is_causal():
    from loops.binding import scores
    truth = torch.arange(4).repeat(2)
    pred = truth.clone()
    pred[0] = 2
    assert scores(pred[:, None], truth) == ([.875], [.5])
    torch.manual_seed(29)
    model = Binder("gru")
    args = torch.randn(8, 8), truth%2, torch.randn(8, 2, 10), torch.randn(8, 4, 6)
    hidden, _ = model(*args, 4, reveal=5)
    revealed, _ = model(*args, 4, reveal=2)
    torch.testing.assert_close(hidden[:, 0], revealed[:, 0])
    assert not torch.allclose(hidden[:, 3], revealed[:, 3])
    _, attention = model(*args, 4, fixed=True)
    torch.testing.assert_close(attention[:, 0], attention[:, -1])


def test_freezing_track_still_allows_marker_read():
    torch.manual_seed(41)
    model = Binder("gru")
    args = torch.randn(8, 8), torch.arange(8)%2, torch.randn(8, 2, 10), torch.randn(8, 4, 6)
    for index, name in enumerate(("track", "marker")):
        _, a = model(*args, 4, fixed=name)
        torch.testing.assert_close(a[:, 0, index], a[:, -1, index])
        assert not torch.allclose(a[:, 0, 1-index], a[:, -1, 1-index])


def test_fixed_address_can_receive_new_color():
    torch.manual_seed(17)
    m = Binder("gru")
    args = torch.randn(4, 8), torch.arange(4)%2, torch.randn(4, 2, 10), torch.randn(4, 4, 6)
    hidden, _ = m(*args, 2, fixed=True, reveal=3)
    revealed, _ = m(*args, 2, fixed=True, reveal=2)
    assert not torch.allclose(hidden[:, 1], revealed[:, 1])


def test_marker_positions_are_read_from_rgb():
    from loops.binding import markers
    frames, _ = draw(torch.zeros(1, 2, 28, 28), torch.tensor([1]),
                     torch.tensor([[2, 0, 3, 1]]), torch.Generator().manual_seed(7))
    xy = markers(frames)[0, :, :2]
    assert xy.sign().tolist() == [[1, -1], [1, 1], [-1, -1], [-1, 1]]
    with pytest.raises(ValueError, match="marker"):
        markers(torch.zeros_like(frames))


@pytest.mark.parametrize("kind", ["mlp", "transition"])
def test_access_factor_only_changes_later_rounds(kind):
    torch.manual_seed(29)
    model = Binder(kind)
    args = torch.randn(4, 8), torch.arange(4)%2, torch.randn(4, 2, 10), torch.randn(4, 4, 6)
    dynamic, _ = model(*args, 4)
    fixed, att = model(*args, 4, fixed=True)
    torch.testing.assert_close(dynamic[:, 0], fixed[:, 0])
    torch.testing.assert_close(att[:, 0], att[:, -1])
