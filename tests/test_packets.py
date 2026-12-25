import pytest
import torch

from loops.packets import N, CIPHER, packets, PacketNet


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_visible_route_uniquely_recovers_answer(stage):
    start, records, version, path, checksum = packets(9, 8, stage, 17)
    assert records.shape == (8, 9, N*(2 if stage >= 3 else 1), 4)
    for i, first in enumerate(start.tolist()):
        node, value = first, 0
        for t, frame in enumerate(records[:, i]):
            key = node if stage == 1 else CIPHER[node].item()
            match = frame[(frame[:, 0] == key) & (frame[:, 1] == version[t, i])]
            assert len(match) == 1
            _, _, node, update = match[0].tolist()
            value ^= update
            assert node == path[t, i]
        assert value == checksum[i]
    again = packets(9, 8, stage, 17)
    assert all(torch.equal(x, y) for x, y in zip(again, (start, records, version, path, checksum)))
    assert not torch.equal(records, packets(9, 8, stage, 18)[1])
    if stage >= 3:
        for t, frame in enumerate(records[:, 0]):
            for k in range(N):
                pair = frame[frame[:, 0] == k]
                assert len(pair) == 2 and (pair[0, 1:] != pair[1, 1:]).all()
    assert torch.equal(records[0], records[-1]) == (stage != 4)


@pytest.mark.parametrize("kind", ["simple", "full", "controlled"])
def test_online_model_uses_no_future_rows_or_order(kind):
    torch.manual_seed(29)
    model = PacketNet(kind).eval()
    start, records, version, _, _ = packets(4, 5, 4, 73)
    end = torch.zeros_like(version)
    end[-1] = 1
    trace = model(start, records, version, end, False)
    prefix = model(start, records[:3].flip(2), version[:3], end[:3], False)
    for key in ("answer", "cursor", "stop"):
        torch.testing.assert_close(trace[key][:3], prefix[key], atol=2e-5, rtol=2e-5)
    assert trace["answer"].shape == (5, 4, 4)
    assert trace["cursor"].shape == (5, 4, N)
    assert torch.isfinite(trace["answer"]).all()
    trace["cursor"][-1, :, 0].sum().backward()
    assert model.address.grad.abs().sum() > 0


def test_known_routing_and_invalid_conditions():
    start, records, version, path, _ = packets(12, 24, 1, 81)
    trace = PacketNet("full")(start, records, version, torch.zeros_like(version), True)
    assert torch.equal(trace["cursor"].argmax(-1), path)
    for depth, stage in [(0, 2), (5, 5)]:
        with pytest.raises(ValueError):
            packets(1, depth, stage, 1)


def test_correct_endpoint_does_not_hide_wrong_path_or_early_exit():
    from loops.packets import measure
    path = torch.tensor([[2, 1, 0], [1, 2, 2]])
    trace = dict(cursor=torch.nn.functional.one_hot(torch.tensor([[0, 1, 0], [1, 2, 2]]), N),
                 answer=torch.ones(2, 3, 4), stop=torch.tensor([[-1., 1., -1.], [1., 1., -1.]]))
    metrics = measure(trace, path, torch.zeros(3, dtype=torch.long))
    assert metrics["destination"] == 1
    assert metrics["path"] == pytest.approx(2/3)
    assert metrics["halt"] == pytest.approx(1/3)
    assert metrics["joint"] == pytest.approx(1/3)
    assert metrics["early"] == pytest.approx(1/3)


def test_feedback_uses_previous_payload_and_first_stop():
    from loops.packets import feedback, online
    batch = packets(24, 24, 4, 117)
    start, records, version, _, _ = batch
    path, values, stops = feedback(batch)
    for i, first in enumerate(start.tolist()):
        node, value = first, 0
        for t, frame in enumerate(records[:, i]):
            tag = version[t, i].item() ^ (value & 1)
            assert stops[t, i].item() == (value == 3 and version[t, i].item() == 1)
            _, _, node, update = frame[(frame[:, 0] == CIPHER[node]) & (frame[:, 1] == tag)][0].tolist()
            value ^= update
            assert node == path[t, i] and value == values[t, i]
    perfect = dict(cursor=torch.nn.functional.one_hot(path, N),
                   answer=torch.nn.functional.one_hot(values, 4), stop=stops.float()*2-1)
    assert online(perfect, path, values, stops)["joint"] == 1
    perfect["stop"][0] = 1
    assert online(perfect, path, values, stops)["joint"] == 0


def test_stop_probe_cannot_read_future_or_change_frozen_model():
    from loops.packet_stop import features
    batch = packets(8, 8, 4, 773)
    m = PacketNet("full", coupled=True).eval()
    trace = m(*batch[:3], None, False)
    before, after = features(trace, batch[2])
    torch.testing.assert_close(before[1:, :, :-1], after[:-1, :, :-1])
    assert not before[0, :, :-1].any()
    assert torch.equal(before[..., -1], batch[2])
    assert not before.requires_grad and not after.requires_grad
    prefix = m(batch[0], batch[1][:4], batch[2][:4], None, False)
    torch.testing.assert_close(prefix["cursor"], trace["cursor"][:4])
    torch.testing.assert_close(prefix["answer"], trace["answer"][:4])


def test_wide_control_keeps_one_state_and_same_addresses():
    batch = packets(3, 5, 1, 23)
    trace = PacketNet("wide")(*batch[:3], torch.zeros_like(batch[2]), True)
    assert (trace["slots"] == 1).all()
    assert torch.equal(trace["cursor"].argmax(-1), batch[3])


def test_interventions_do_not_modify_the_reference_or_relabel_the_task():
    from loops.packet_stop import interventions
    batch = packets(8, 8, 4, 883)
    model = PacketNet("full", True).eval()
    original = batch[1].clone()
    trace = model(*batch[:3], None, False)
    rows = interventions(model, batch)
    assert set(rows) == {"fixed_read", "no_links", "no_population", "new_names"}
    assert torch.equal(original, batch[1])
    replay = model(*batch[:3], None, False)
    for k in trace:
        torch.testing.assert_close(trace[k], replay[k])
