import numpy as np
import torch

from scripts import protein1048_issue as issue


def test_rehearsal_splits_and_seed_controls():
    a = issue.splits(5048,3)
    b = issue.splits(6048,3)
    assert a.shape==(32,3,128) and not np.array_equal(a,b)
    for row in a:
        np.testing.assert_array_equal(np.sort(row,1),np.tile(np.arange(128),(3,1)))
    for group in a.reshape(8,4,3,128):
        q = group[:,:,-32:].transpose(1,0,2).reshape(3,-1)
        np.testing.assert_array_equal(np.sort(q,1),np.tile(np.arange(128),(3,1)))


def test_update_local_only_and_deterministic():
    torch.manual_seed(7)
    model = issue.net.Recover()
    before = {k:v.clone() for k,v in model.state_dict().items()}
    refs = torch.randint(0,8,(2,128,11)).float()
    a,tr = issue.adapt(model,refs,5048,False)
    b,second = issue.adapt(model,refs,5048,False)
    c,other = issue.adapt(model,refs,5048,True)
    np.testing.assert_array_equal(tr,second)
    assert tr.shape==(32,3) and np.isfinite(other).all()
    assert not np.array_equal(tr,other)
    for key,v in model.state_dict().items():
        assert torch.equal(v,before[key])
        assert torch.equal(a.state_dict()[key],b.state_dict()[key])
    assert not torch.equal(a.shared.weight,c.shared.weight)


def test_query_padding_and_projection():
    refs = torch.randint(0,6,(2,128,11)).float()
    q = [np.ones((17,5)),np.arange(155).reshape(31,5)]
    z,lengths = issue.visible(refs,q)
    net = issue.net.Recover()
    first = issue.predict(net,z,refs,lengths)
    z[0,145:] = 50.
    second = issue.predict(net,z,refs,lengths)
    assert first.shape==(48,6)
    np.testing.assert_allclose(first,second,atol=2.e-7)
    for block in (first[:17],first[17:]):
        np.testing.assert_allclose(block.mean(0),.5)
        assert block.min()>=0 and block.max()<=1
