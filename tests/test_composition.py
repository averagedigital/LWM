import torch
from loops.operator_workspace import Workspace, programs


def test_freezing_preserves_primitive_decoder_and_trains_composition():
    from loops.composition import freeze, association
    m = freeze(Workspace("operator"))
    ids = programs(16, 6, 9, False)
    loss = association(m, ids)
    loss.backward()
    assert m.combine.weight.grad.norm() > 0
    assert all(not p.requires_grad for layer in (m.ops, m.decode) for p in layer.parameters())
    assert association(Workspace("matrix"), ids) < 1e-10


def test_shear_is_nonlinear_and_order_matters():
    from loops.composition import shear
    x = torch.tensor([[[1.,0.,0.,0.]]])
    ab = torch.tensor([[0,1]])
    y = shear(ab, x)
    assert y[0,0,1].allclose(torch.tanh(torch.tensor(1.)))
    assert y[0,0,2] > 0 and shear(ab.flip(1), x)[0,0,2] == 0
    assert not torch.allclose(2*y, shear(ab, 2*x))
    assert torch.allclose(x, shear(torch.tensor([[0,3]]), x))


def test_hybrid_initially_matches_product():
    from loops.composition import Hybrid
    m = Hybrid(False)
    a,b = torch.randn(2, 8, 16)
    torch.testing.assert_close(m.compose(a,b), Workspace("matrix").compose(a,b))
    m.compose(a,b).sum().backward()
    assert any(p.grad is not None and p.grad.norm()>0 for p in m.correction.parameters())


def test_segment_trees_preserve_order_and_replay():
    from loops.composition import Hybrid, compile_slots, apply_slots
    ids = programs(12, 8, 91, True)
    x = torch.randn(12, 5, 4)
    for nonlinear in (False, True):
        m = Hybrid(nonlinear)
        with torch.no_grad():
            m.ops.weight.add_(torch.randn_like(m.ops.weight)*.05)
        expected = x
        for op in m.ops(ids).unbind(1):
            expected = m.answer(op, expected)
        for tree in ("balanced","left","right"):
            for count in (1,2,4,8):
                slots = compile_slots(m, ids, count, tree)
                assert slots.size(1) == count
                if count == 8 or not nonlinear:
                    torch.testing.assert_close(apply_slots(m, slots, x), expected, atol=1e-5, rtol=1e-5)


def test_primitives_recover_nonlinear_replay_outside_fit_range():
    from loops.composition import fit_primitives, Hybrid, shear, compile_slots, apply_slots
    torch.manual_seed(29)
    m = Hybrid(True)
    ids = torch.arange(6)[:,None]
    x = torch.rand(6,128,4)*2-1
    fit_primitives(m, [(ids, x, shear(ids,x))])
    long = programs(32,16,703,True)
    fresh = torch.randn(32,12,4)*3
    replay = apply_slots(m,compile_slots(m,long,16,"balanced"),fresh)
    torch.testing.assert_close(replay, shear(long,fresh), atol=1e-4, rtol=1e-4)


def test_single_shear_slot_cannot_represent_nested_updates_at_required_tolerance():
    from loops.composition import Hybrid, shear
    corners = torch.tensor([[[-1.,0,0,0], [1.,0,0,0], [-1.,1,0,0], [1.,1,0,0]]])
    def difference(y):
        return y[:,0,2] - y[:,1,2] - y[:,2,2] + y[:,3,2]
    target = shear(torch.tensor([[0,1]]), corners)
    # A separable sum has zero mixed difference. Four errors of at most
    # 0.1 could change that difference by at most 0.4.
    assert difference(target).abs().item() > .4
    slot = torch.arange(32).float()[None]/32
    assert difference(Hybrid(True).answer(slot,corners)).abs().item() < 1e-6


def test_bound_keeps_dependent_ops_and_merges_compatible_ones():
    from loops.composition import pack_bounded, apply_slots, Hybrid
    m = Hybrid(True)
    with torch.no_grad():
        m.ops.weight[0,17] = 1
        m.ops.weight[1,22] = 1
    ids = torch.tensor([[0,1],[1,0],[1,1]])
    x = torch.rand(3, 32, 4)*2-1
    bank = pack_bounded(m.ops(ids))
    assert {int(row): slots.size(1) for rows,slots in bank for row in rows} == {0:2,1:1,2:1}
    expected = apply_slots(m, m.ops(ids), x)
    for rows,slots in bank:
        torch.testing.assert_close(apply_slots(m,slots,x[rows]), expected[rows])


def test_uniform_control_preserves_slot_count_and_all_operations():
    from loops.composition import uniform_slots, Hybrid, apply_slots
    m = Hybrid(True)
    with torch.no_grad():
        m.ops.weight[0,17] = 1
    x = torch.zeros(1,1,4)
    x[...,0] = 1.
    slots = uniform_slots(m,torch.zeros(1,7,dtype=torch.long),3)
    assert slots.shape == (1,3,32)
    torch.testing.assert_close(apply_slots(m,slots,x)[0,0,1], 7*torch.tanh(torch.tensor(1.)))
