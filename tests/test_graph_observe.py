import torch


def test_hidden_inputs_are_independent_and_oracle_follows_references():
    from loops.graph_observe import hidden, reveal
    x,e,q,candidates,values,oracle,y=hidden(64,3,7,"cpu")
    row=torch.arange(len(x))
    assert x[row[:,None],candidates,:2].eq(.5).all()
    assert ((values.sum(1)>0)&(values.sum(1)<8)).any()
    assert torch.equal(x,hidden(64,3,7,"cpu")[0])
    node=q
    for _ in range(3):
        node=e[row,node,0]
    assert torch.equal(node,candidates[row,oracle])
    changed=reveal(x,candidates,values,oracle)
    assert ((changed!=x).any(-1).sum(1)==1).all()
    assert torch.equal(changed[row,node,:2].argmax(1),y)


def test_symbol_sampling_only_uses_corresponding_observation_class():
    from loops.graph_observe import symbols
    y=torch.arange(7).repeat(10)
    p=torch.eye(7)[y]
    x=torch.eye(7).repeat(4,1)
    assert torch.equal(symbols(p,y,x,123),x)
