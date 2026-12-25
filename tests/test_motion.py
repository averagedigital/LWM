import torch

from transfer.motion import Motion, clip, objective


def test_reversal_swaps_horizontal_motion_without_changing_appearance():
    x = torch.zeros(2, 2, 28, 28)
    x[:, 0, 9, 10] = 1
    x[:, 1, 6, 3] = 1
    video = clip(x, torch.tensor([0, 1]))
    assert video.shape == (2, 9, 56, 60)
    torch.testing.assert_close(video[0], video[1].flip(0))
    torch.testing.assert_close(video[:, 4, :, 16:44], x.flatten(1, 2))
    assert video[0, :, 9].argmax(1).tolist() == list(range(34, 17, -2))
    assert video[0, :, 34].argmax(1).tolist() == list(range(11, 28, 2))


def test_text_readout_cannot_train_the_workspace():
    torch.manual_seed(17)
    m = Motion()
    h = torch.randn(3, 5, 64, requires_grad=True)
    y = torch.arange(5)
    x, s = torch.rand(5, 784), torch.rand(5, 65, 65)
    a = objective(m, h, x, s, y, y%4, True)
    a.backward()
    assert m.text.weight.grad.abs().sum() > 0
    before = h.grad.clone()
    with torch.no_grad():
        m.text.weight.zero_()
    h.grad = None
    objective(m, h, x, s, y, y%4, True).backward()
    torch.testing.assert_close(h.grad, before)
    assert h.grad[2].abs().sum() > 0


def test_joint_pair_requires_same_voice_and_both_questions():
    from transfer.motion import joint_pair

    truth = torch.tensor([1, 2, 3, 4])
    audio = torch.tensor([[1, 2, 3, 0], [1, 2, 0, 4]])
    assert joint_pair(truth, truth, audio, truth) == .5
    assert joint_pair(truth, torch.tensor([1, 2, 0, 4]), audio, truth) == .25
    assert joint_pair(truth.flip(0), truth, audio, truth) == 0


def test_single_still_frame_cannot_select_a_lane_by_question():
    torch.manual_seed(29)
    m = Motion()
    still = torch.rand(3, 1, 56, 60).expand(-1, 9, -1, -1)
    torch.testing.assert_close(m.video(still, torch.rand(3, 768)),
                               m.video(still, torch.rand(3, 768)), atol=1e-5, rtol=1e-5)
