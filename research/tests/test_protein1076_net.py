import numpy as np
import torch
from scripts import protein1076_net as m


def test_partial_is_exact_extension_on_complete_panels():
    torch.manual_seed(4)
    model = m.net.Recover()
    z = torch.randn(4,17,66)
    ref = torch.randint(0,20,(4,8,6)).float()
    for a,b in zip(m.partial(model,z,ref,m.net.HIDDEN),model(z,ref,m.net.HIDDEN),strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_absent_channels_have_no_loss_or_gradient():
    torch.manual_seed(2)
    model = m.net.Recover()
    cells = torch.randint(0,10,(2,32,11)).float()
    cells[:,:,1:5] = torch.nan
    cells[:,:,10] = torch.nan
    z = m.net.features(cells[:,:,[0]],[0])
    hidden = [5,6,7,8,9]
    out = m.partial(model,z,cells[:,:16,hidden],hidden)
    loss = m.net.loss(out,m.net.ranks(cells[:,16:,hidden])).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert model.decode[-1].weight.grad[10].abs().sum()==0
    assert model.decode[-1].weight.grad[9].abs().sum()>0


def test_same_masks_and_controlled_displacement():
    available = [0,5,6,7,8,9]
    for i in range(40):
        measured,hidden = m.roles(available,np.random.default_rng(i))
        assert not set(measured)&set(hidden) and set(measured+hidden)==set(available)
        assert 1<=len(measured)<=5 and 1<=len(hidden)<=6
    x = np.arange(2*9*11).reshape(2,9,11)
    y = m.displace(x,[5,6,7])
    np.testing.assert_array_equal(y[:,:,:5],x[:,:,:5])
    np.testing.assert_array_equal(y[:,:,5:8],np.roll(x[:,:,5:8],1,axis=1))
