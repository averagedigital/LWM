import torch

from loops.reliability import degrade, fuse, partitions


def test_mask_is_centered_and_nonmutating():
    x = torch.ones(3,32,1)
    assert degrade(x,16).sum()==48
    assert (degrade(x,16)[:,8:24]==0).all()
    assert x.sum()==96


def test_fusion_respects_confidence():
    a = torch.tensor([[2.,-2.]])
    assert torch.equal(fuse(a,-a,torch.ones(1,1)),a)
    assert torch.equal(fuse(a,-a,torch.zeros(1,1)),-a)


def test_same_recording_stays_on_same_side_across_tasks():
    z = torch.randn(10,6,25)
    y = torch.zeros(10,6,dtype=torch.long)
    x,target,group,held,test = partitions(z,y,torch.arange(7,10))
    assert x.shape==(40,4)
    assert test.sum()==12
    assert (group.bincount()==10).all()
    assert (held.reshape(4,10)==held[:10]).all()


def test_calibration_prefers_reliable_channel(tmp_path):
    import json
    from loops.reliability import calibrate
    torch.manual_seed(7)
    a = torch.tensor([3.,-3.]).expand(12,1,2)
    v = -a
    calibrate(dict.fromkeys([0,8,16,24],a),dict.fromkeys([0,12,16],v),
              torch.zeros(12,1,dtype=torch.long),torch.arange(8),torch.arange(8,12),7,tmp_path)
    stats = json.loads((tmp_path/"gate-7.json").read_text())
    assert stats["0-clean"]["audio_weight"]>.5
    assert stats["0-clean"]["gate"]==[1.,1.]


def test_calibration_split_excludes_reader_examples():
    from loops.reliability import calibration_split
    train = torch.arange(100,300)
    fit,cal = calibration_split(train,17)
    assert len(cal)==40
    assert torch.equal(torch.cat((fit,cal)).sort().values,train)
    assert torch.equal(cal,calibration_split(train,17)[1])
