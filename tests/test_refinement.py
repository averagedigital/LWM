import torch
from torch.nn import functional as F

from vision.segmentation.model import Pets
from vision.segmentation.refinement import uniform_loss


def test_uniform_average_uses_final_labels_only_and_ignores_stop():
    torch.manual_seed(17)
    m = Pets()
    x = torch.randn(4, 3, 64, 64)
    labels = (torch.arange(4)%2, torch.arange(4), torch.ones(4, 64, 64))
    labels[2][:, :8] = -1
    with torch.no_grad():
        pixels, h, valid = m.start(x, 3)
        errors = []
        for _ in range(3):
            h, ctx = m.advance(pixels, h, valid, torch.ones(4, 3))
            a, b, mask = [m.decode(i, ctx[:, i], pixels) for i in range(3)]
            errors.extend([F.cross_entropy(a, labels[0]), F.cross_entropy(b, labels[1]),
                           F.binary_cross_entropy_with_logits(mask[:, 8:], labels[2][:, 8:])])
            h, valid, _, _ = m.population(h, valid)
    loss = uniform_loss(m, x, labels, 3)
    torch.testing.assert_close(loss, torch.stack(errors).mean())
    loss.backward()
    assert all(p.grad is None for p in m.stop.parameters())
    assert m.core.seed.grad.abs().sum() > 0


def test_targets_reward_only_lower_next_loss():
    from vision.segmentation.decisions import gains
    error = torch.tensor([[[1., 0., 3.], [2., 0., 1.], [0., 1., 4.]]])
    torch.testing.assert_close(gains(error), torch.tensor([[[-1., 0., 2.], [2., -1., -3.]]]))


def test_value_stops_per_task_and_selector_can_recover_earlier_state():
    from vision.segmentation.decisions import decide
    from vision.segmentation.refinement import states
    torch.manual_seed(29)
    model = Pets().eval()
    x = torch.randn(4, 3, 64, 64)

    def policy(ctx):
        return ctx.new_tensor([-1., 1., 0.]).expand(len(ctx), -1)

    with torch.no_grad():
        history = list(states(model, x, 3))
        for mode, expected in (("value", [1, 3, 1]), ("selector", [1, 1, 1])):
            out, steps = decide(model, x, 3, policy, mode)
            assert steps.tolist() == [expected]*4
            for i, t in enumerate(expected):
                pixels, ctx = history[t-1]
                torch.testing.assert_close(out[i], model.decode(i, ctx[:, i], pixels))


def test_training_only_changes_decision_heads():
    from vision.segmentation.decisions import learn
    torch.manual_seed(17)
    m = Pets().eval().requires_grad_(False)
    x = torch.randn(8, 3, 64, 64)
    targets = [torch.arange(8)%2, torch.arange(8), torch.ones(8, 64, 64)]
    old = {k: v.clone() for k, v in m.state_dict().items()}
    value, selector = learn(m, x, targets, rounds=3, epochs=2)
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, old[k])
    for head in (value, selector):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
