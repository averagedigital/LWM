import torch

from vision.segmentation.distill import partition, teacher_targets


def test_holdout_is_disjoint_reproducible_and_stratified():
    rows = [(str(i), i//10, i//5) for i in range(20)]
    train, val = partition(rows)
    assert (train, val) == partition(rows)
    assert not set(train).intersection(val)
    assert sorted(train+val) == sorted(rows)
    assert sorted(r[2] for r in val) == list(range(4))


def test_teacher_only_uses_strict_improvements_for_each_task():
    losses = torch.tensor([[[1., 2., 1.], [2., 1., 1.], [0., 3., 2.]]])
    ctx = torch.arange(9.).view(1, 3, 3, 1).requires_grad_()
    target, improved = teacher_targets(ctx, losses)
    assert improved.tolist() == [[True, True, False]]
    assert target[0, :2, 0].tolist() == [6., 4.]
    assert not target.requires_grad
