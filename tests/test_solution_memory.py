import torch

from vision.segmentation.solution_memory import SolutionMemory, train_memory, predict
from vision.segmentation.rounds import Recurrent


def test_solution_memory_writes_per_task_without_overwriting_work():
    m = SolutionMemory()
    previous = torch.zeros(4, 3, 64)
    current = torch.ones_like(previous)
    with torch.no_grad():
        for i, gate in enumerate(m.gates):
            gate[-1].weight.zero_()
            gate[-1].bias.fill_(1 if i == 1 else -1)
    result, write = m(previous, current)
    assert write.tolist() == [[False, True, False]]*4
    torch.testing.assert_close(result[:, 1], current[:, 1])
    torch.testing.assert_close(result[:, 0], previous[:, 0])
    assert previous.sum() == 0 and current.min() == 1


def test_streaming_solution_matches_first_when_writes_disabled():
    torch.manual_seed(29)
    model = Recurrent("staged").eval()
    x = torch.randn(4, 3, 64, 64)
    data = [x, torch.arange(4)%2, torch.arange(4), torch.ones(4, 64, 64)]
    old = {k: v.clone() for k, v in model.state_dict().items()}
    memory = train_memory(model, data, epochs=2)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, old[k])
    assert all(any(p.grad is not None and p.grad.isfinite().all() for p in g.parameters())
               for g in memory.gates)
    with torch.no_grad():
        for gate in memory.gates:
            gate[-1].weight.zero_()
            gate[-1].bias.fill_(-1)
        first = next(model.trace(x, 8))
        out, chosen = predict(model, memory, x)
        assert chosen.eq(1).all()
        for i in range(3):
            torch.testing.assert_close(out[i], model.decode(i, first.context[:, i], first.pixels))
