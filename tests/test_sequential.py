import torch

from vision.sequential import TASKS, distances, dataset, Sequential, measure


def test_distances_do_not_cross_walls_or_wrap_rows():
    assert distances({0, 1, 2, 8, 9, 11}, 0) == {0: 0, 1: 1, 2: 2, 9: 1, 11: 3}


def test_paired_examples_and_labels():
    for hard in (False, True):
        x, task, y = dataset(16, 29, hard, set())
        assert len(y) == 32*len(TASKS)
        assert torch.equal(y[::2], 1-y[1::2])
        for grid, k, target in zip(x, task, y):
            cells = lambda i: set(grid[i].flatten().nonzero().flatten().tolist())
            name = TASKS[k]
            if name in ("maze", "connected", "spatial"):
                s, a, b = [next(iter(cells(i))) for i in (1, 2, 3)]
                d = distances(cells(0), s)
                if name == "maze":
                    answer = d[a] < d[b]
                elif name == "connected":
                    answer = a in d
                else:
                    answer = (s//9-a//9)**2+(s%9-a%9)**2 < (s//9-b//9)**2+(s%9-b%9)**2
            elif name == "logic":
                answer = len(cells(0) & cells(1))%2
            elif name == "matching":
                j = next(iter(cells(1)))%9
                for _ in range(5 if hard else 2):
                    j = int(grid[0, j].argmax())
                answer = j == next(iter(cells(2)))%9
            else:
                answer = int(grid[0, 0, 0] == grid[0, 0, 7])
            assert int(answer) == target


def test_stream_only_reveals_current_bit_and_pairs_are_strict():
    x, task, y = dataset(4, 17, False, set())
    m = Sequential("fixed")
    frames = m.frames(x, task)
    stream = frames[task == TASKS.index("stream")]
    torch.testing.assert_close(stream[::2, -1], stream[1::2, -1])
    assert (stream[::2, 0] != stream[1::2, 0]).any()
    assert measure(y, y) == [1., 1.]
    assert measure(torch.zeros_like(y), y) == [.5, 0.]
    for mode in ("fixed", "dynamic"):
        model = Sequential(mode)
        out = list(model.trace(x, task, 3))
        assert len(out) == 3 and out[-1].shape == (len(y), 2)
        out[-1].square().mean().backward()
        assert model.core.read.in_proj_weight.grad.isfinite().all()


def test_initial_bias_is_the_only_change_and_remains_trainable():
    torch.manual_seed(29)
    original = Sequential("fixed")
    torch.manual_seed(29)
    model = Sequential("fixed", open_init=True)
    for name, p in model.named_parameters():
        expected = original.state_dict()[name]
        if name == "core.activate.bias":
            expected = expected + torch.tensor([0., 1.])
        torch.testing.assert_close(p, expected)
    x, task, _ = dataset(2, 17, False, set())
    next(model.trace(x, task, 1)).square().mean().backward()
    assert model.core.activate.bias.grad.abs().sum() > 0
