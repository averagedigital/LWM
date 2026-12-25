import torch

from transfer.tracking import Tracker, scene, crops


def test_crossing_and_hidden_tracks_share_underlying_scene():
    x = torch.ones(8, 2, 28, 28)
    x[:, 1] *= .5
    def draw(kind):
        return scene(x, kind, torch.Generator().manual_seed(7))

    visible, xy, hidden = draw("crossing")
    masked, same, missing = draw("occluded")
    assert not hidden.any()
    assert missing.sum((1, 2)).tolist() == [3]*8
    torch.testing.assert_close(xy, same)
    assert (xy[:, 0, 0, 0] > xy[:, 1, 0, 0]).all()
    assert (xy[:, 0, -1, 0] < xy[:, 1, -1, 0]).all()
    assert (xy[:, 0, 4] == xy[:, 1, 4]).all()
    assert torch.equal(visible[~missing.any(1)], masked[~missing.any(1)])
    assert (visible > masked).any()
    assert (xy >= 0).all() and (xy <= torch.tensor([32, 28])).all()


def test_aligned_crops_recover_digits_in_motion():
    x = torch.rand(4, 2, 28, 28)
    video, xy, _ = scene(x, "lanes", torch.Generator().manual_seed(12))
    torch.testing.assert_close(crops(video, xy.float()), x.flatten(2))


def test_tracker_needs_only_pixels_and_learns_from_location_error():
    x = torch.rand(3, 2, 28, 28)
    video, xy, _ = scene(x, "crossing", torch.Generator().manual_seed(3))
    model = Tracker()
    prediction = model(video)
    assert prediction.shape == xy.shape
    (prediction-xy).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad.abs().sum() > 0 for p in model.parameters())


def test_unseen_crossing_times_are_not_centered():
    xy = scene(torch.ones(12, 2, 28, 28), "shifted", torch.Generator().manual_seed(7))[1]
    matches = (xy[:, 0] == xy[:, 1]).all(-1)
    assert matches.sum(1).eq(1).all()
    assert set(matches.nonzero()[:, 1].tolist()) == {3, 5}
    assert (xy >= 0).all() and (xy <= torch.tensor([32, 28])).all()


def test_tracking_readout_accepts_no_coordinates_or_direction():
    from transfer.tracking import Tracked

    m = Tracked()
    assert isinstance(m.tracker, Tracker)
    x = torch.rand(3, 9, 56, 60)
    q = torch.rand(3, 768)
    assert m.video(x, q).shape == (3, 64)
    torch.testing.assert_close(m.video(x, q)[0], m.video(x[:1], q[:1])[0], atol=1e-5, rtol=1e-5)


def test_tracked_model_requires_both_checkpoints(tmp_path):
    import pytest
    from transfer.tracking import Tracked
    from transfer.motion import Motion

    torch.save(Motion().state_dict(), tmp_path/"17-contrastive.pt")
    with pytest.raises(FileNotFoundError):
        Tracked.restore(tmp_path, tmp_path, 17)
    tracker = Tracker()
    torch.save(tracker.state_dict(), tmp_path/"tracker-17.pt")
    model = Tracked.restore(tmp_path, tmp_path, 17)
    assert not model.training
    x = torch.rand(2, 9, 56, 60)
    torch.testing.assert_close(model.tracker(x), tracker(x))


def test_round_comparison_accounts_for_every_change():
    from transfer.tracking import Tracked, rounds

    m = Tracked().eval()
    frames = torch.rand(3, 9, 56, 60)
    ask = torch.rand(6, 768)
    h, _ = m(m.video(frames.repeat(2, 1, 1, 1), ask))
    truth = m.text(h).argmax(1)
    result = rounds(m, frames, ask, truth)
    assert result["second"] == 6 and result["regressed"] == 0
    assert result["first"] + result["fixed"] == 6
