import pytest
import torch

from loops.domains import grid_split, tokens, normalize, spectrum


def test_grid_split_by_talker():
    splits = grid_split(["s01_a","s01_b","s02_a","s03_a","s04_a","s05_a"])
    assert splits[0]==splits[1]
    assert set(splits)=={0,1}
    with pytest.raises(ValueError):
        grid_split(["s01_a","s01_a"])


def test_features_use_train_statistics_only():
    x = torch.tensor([[[1.,0.]],[[3.,0.]],[[10.,0.]]])
    z = normalize(x,torch.tensor([True,True,False]))
    assert z[2,0,0]>4 and z.isfinite().all()
    assert tokens("Hello, WORLD!")==tokens("hello world")
    assert tokens("one two")!=tokens("two one")
    assert len(tokens(""))==48
    assert spectrum(torch.zeros(4000),16).shape==(16,64)


def test_grid_rejects_shared_or_duplicate_identifiers():
    from loops.domains import annotations
    assert annotations(["s01_a|BIN BLUE SP AT F TWO NOW"])["s01_a"]==["BIN","BLUE","AT","F","TWO","NOW"]
    with pytest.raises(ValueError):
        annotations(["s01_a|BIN BLUE AT F TWO NOW"]*2)
    with pytest.raises(ValueError):
        annotations(["s01_a|BIN BLUE AT F TWO"])


def test_covtype_width_and_labels():
    from loops.domains import cover
    rows = torch.zeros(10,55)
    rows[:,-1]=torch.arange(10)%7+1
    xs,y,split = cover(rows)
    assert xs[0].shape==(10,9,6)
    assert torch.equal(y[:,0],torch.arange(10)%7)
    assert split.sum()==2
    with pytest.raises(ValueError):
        cover(rows[:,:52])
    rows[0,-1] = 8
    with pytest.raises(ValueError):
        cover(rows)


def test_audio_split_keeps_all_test_clips_and_excludes_shared_sources():
    from loops.domains import audio_split
    fold = torch.tensor([1,1,2,3,4,5,5])
    source = torch.tensor([1,2,3,4,5,2,2])
    train,test = audio_split(fold,source,5)
    assert train.tolist()==[0,2,3,4]
    assert test.tolist()==[5,6]
    with pytest.raises(ValueError):
        audio_split(fold,source,0)
