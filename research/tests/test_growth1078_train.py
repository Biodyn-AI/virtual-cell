import numpy as np
import torch
from scripts import growth1078_train as model


def test_response_reference_preserves_linear_independence_and_negative_branch():
    s = np.array([-.2,.7,1.3,.7,.8,.9])
    ref = np.array([[-.2]*3,[.49,.56,.63],[.7,.8,.9]])
    x,y = model.fractional(np.r_[s,ref.ravel()][None])
    np.testing.assert_allclose(x[:,0],np.arcsinh(4.8))
    np.testing.assert_allclose(y,0.,atol=1.e-14)


def test_separate_assay_layers_and_symmetric_surface():
    net = model.fresh(83)
    x = torch.randn(13,6)
    for k in range(3):
        q = net(x.roll(3,1),k)
        torch.testing.assert_close(net(x,k).reshape(-1,3,3),q.reshape(-1,3,3).transpose(1,2))
    assert not torch.equal(net(x,1),net(x,2))


def test_target_readout_reset_and_untouched_source_heads():
    first = model.fresh(83)
    second = model.fresh(83)
    x = torch.randn(17,6)
    y = torch.randn(17,9)
    before = first.heads[2].weight.clone()
    model.optimize(first,[(x,y),(x,y)],False,83,4)
    torch.testing.assert_close(first.heads[2].weight,before)
    assert not torch.equal(first.body[0].weight,second.body[0].weight)
    source = first.heads[0].weight.clone()
    model.optimize(first,[(x,y),(x,y)],True,83,4)
    torch.testing.assert_close(first.heads[0].weight,source)
    assert not torch.equal(first.heads[2].weight,before)
