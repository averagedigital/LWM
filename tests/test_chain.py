import torch

from loops.chain import Chain, data, macs


def test_compute_controls_match_the_repeated_budget():
    budget = macs("shared")
    for mode in ("untied", "wide", "global"):
        assert abs(macs(mode)/budget-1) < .01
    assert len({id(p) for p in Chain("shared").parameters()}) < len(list(Chain("untied").parameters()))


def test_shuffled_pointer_chain_matches_terminal_label():
    op, edges, labels, query = data(10, 123)
    for i in (0, 5):
        node = query[i]
        for _ in range(8):
            node = edges[i, node, 0]
        assert op[i, node].argmax() == labels[i, query[i]]


def test_extra_rounds_do_not_change_prefix_or_use_future_values():
    op, edges, _, query = data(5, 177)
    m = Chain("shared")
    z = m(op, edges)
    assert z.shape == (5, 8, 18, 2)
    other = op.clone()
    other[:, :, :2] = op[:, :, :2].flip(-1)
    torch.testing.assert_close(z[0, :7, query[0]], m(other, edges)[0, :7, query[0]])
    torch.testing.assert_close(m(op, edges, 1), z[:, :1])


def test_terminal_only_matches_full_trace_and_measured_linear_cost():
    from loops.chain import MODES

    op, edges, _, _ = data(3, 555)
    assert "transition" in MODES
    for mode in MODES:
        model = Chain(mode)
        z = model(op, edges)
        torch.testing.assert_close(model(op, edges, terminal=True), z[:, -1])
        assert abs(macs(mode)/macs("shared")-1) < .01
        if mode == "transition":
            from core.adaptive import Transition
            assert any(isinstance(layer, Transition) for layer in model.modules())


def test_shared_weights_extend_past_training_depth():
    op, edges, labels, _ = data(5, 177, depth=12)
    assert labels.shape == (5, 26)
    for mode in ("transition", "shared"):
        z = Chain(mode)(op, edges, 16)
        assert z.shape == (5, 16, 26, 2)


def test_component_controls_keep_graph_messages_and_depth():
    from loops.components import CASES, build

    op, edges, _, query = data(5, 177)
    flipped = op.clone()
    flipped[..., :2] = op[..., :2].flip(-1)
    torch.manual_seed(17)
    reference = Chain("transition")
    for case in CASES:
        torch.manual_seed(17)
        model = build(case)
        z = model(op, edges)
        torch.testing.assert_close(model.project(op.new_ones(1, 23)), reference.project(op.new_ones(1, 23)))
        torch.testing.assert_close(z[0, :7, query[0]], model(flipped, edges)[0, :7, query[0]])
        if case == "transition":
            torch.testing.assert_close(z, reference(op, edges))
        if case in ("always", "unrouted", "simple"):
            _, gate, links = model.core.advance(torch.randn(16, 1, 8), torch.randn(16, 1, 8), False)
            if case != "unrouted":
                assert gate.all()
            if case != "always":
                assert not links.any()
