import torch

from vision.reasoning import questions, balanced, Reasoner


def test_questions_refer_to_annotated_centers_and_counts():
    objects = {"cat": [(.1, .2), (.3, .7)], "dog": [(.8, .7)], "cup": [(.2, .8)]}
    answers = {(task, q): a for task, q, a in questions(objects)}
    assert answers["count", "how many cat"] == 2
    assert answers["left", "is cup left of dog"] == 1
    assert answers["left", "is dog left of cup"] == 0
    assert answers["compare", "more cat than dog"] == 1
    assert answers["quadrant", "any cat top left"] == 1
    assert answers["quadrant", "any cat bottom right"] == 0
    assert ("left", "is cat left of dog") not in answers


def test_balancing_preserves_image_ids_and_labels():
    rows = [(i, "left", "is cup left of dog", int(i == 2)) for i in range(5)]
    result = balanced(rows)
    assert len(result) == 2 and sorted(r[-1] for r in result) == [0, 1]
    assert set(result).issubset(rows) and result == balanced(rows)


def test_questions_and_pixels_reach_workspace():
    torch.manual_seed(29)
    q = torch.tensor([[0, 1, 2], [3, 1, 2]])
    for kind in ("one", "four", "transformer", "question"):
        m = Reasoner(kind, 4)
        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        out = m(x, q)
        assert out.shape == (2, 4)
        out.square().mean().backward()
        assert m.words.weight.grad.abs().sum() > 0
        if kind == "question":
            assert x.grad is None
        else:
            assert x.grad.abs().sum() > 0


def test_question_is_invariant_to_batch_padding_length():
    torch.manual_seed(29)
    model = Reasoner("question", 5).eval()
    x = torch.zeros(1, 3, 64, 64)
    torch.testing.assert_close(model(x, torch.tensor([[2, 3]])),
                               model(x, torch.tensor([[2, 3, 0, 0]])))
