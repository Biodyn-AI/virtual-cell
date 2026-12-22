import numpy as np
import pytest
import torch
from scripts import systems_protein_twins as m


def test_two_panels_unique_and_reproducible():
    # The encoded row number lets us verify the split without passing identity to a network.
    visible = np.repeat(np.arange(6*768).reshape(6,3,256,1),5,axis=3)
    hidden = np.repeat(visible[:,:,:,:1],6,axis=3)
    bank = [(np.arange(6),np.ones(6)/6,[np.arange(i*3,i*3+3) for i in range(6)])]
    x = visible.reshape(-1,256,5)
    y = hidden.reshape(-1,256,6)
    a,b = m.draw(np.random.default_rng(42),(x,y,bank))
    np.testing.assert_equal(a,b[:,:,:5])
    np.testing.assert_equal(np.sort(a[:,:,0],axis=1).astype(int)%768,np.tile(np.arange(768),(6,1)))
    assert np.unique(a[:,:,0]).size==4608
    for i,arr in enumerate(m.draw(np.random.default_rng(42),(x,y,bank))):
        np.testing.assert_equal(arr,(a,b)[i])


def test_direct_block_system_and_permutation_equivariance():
    rng = np.random.default_rng(9)
    z = torch.tensor(rng.normal(size=(4,13,5)),requires_grad=True)
    t = torch.tensor(rng.normal(size=(4,13,3)))
    q = torch.tensor(rng.normal(size=(4,21,5)))
    design = np.zeros((52,25))
    for j in range(4):
        design[j*13:(j+1)*13,:5] = z[j].detach()
        design[j*13:(j+1)*13,(j+1)*5:(j+2)*5] = z[j].detach()
    w = np.linalg.solve(design.T@design+np.diag([2.]*5+[8.]*20),design.T@t.numpy().reshape(52,-1))
    w = w.reshape(5,5,-1)
    actual = m.update(z,q,t)
    np.testing.assert_allclose(actual.detach(),q.numpy()@(w[0]+w[1:]),rtol=0.,atol=2.e-13)
    torch.testing.assert_close(m.update(z.flip(0),q.flip(0),t.flip(0)),actual.flip(0))
    actual.sum().backward()
    assert torch.isfinite(z.grad).all()


def test_reference_branch_never_requires_the_other_panel_and_queries_permute():
    torch.manual_seed(31)
    net = m.Twins()
    x = torch.randint(0,8,(3,37,5)).float()
    y = torch.randint(0,8,(3,11,6)).float()
    def read(q,ref):
        return net(m.features(torch.cat([x[:,:11],q],1)),ref)
    original,initial = read(x[:,11:],y)
    reverse,start = read(x[:,11:].flip(1),y)
    torch.testing.assert_close(original,reverse.flip(1))
    torch.testing.assert_close(initial,start.flip(1))
    changed = read(x[:,11:],y.roll(1,1))
    torch.testing.assert_close(initial,changed[1])
    assert not torch.allclose(original,changed[0])
    torch.testing.assert_close(original.mean(1),torch.full((3,6),.5))
    assert m.consistency(original,original,'full')==0
    assert m.consistency(original,original,'shuffled')>0
    assert m.consistency(original,reverse,'single')==0
    with pytest.raises(ValueError):
        m.consistency(original,reverse,'wrong')


def test_padded_inference_and_all_ties():
    torch.manual_seed(7)
    model = m.Twins()
    x = torch.zeros(2,150,5)
    x[1] = torch.randint(0,5,(150,5)).float()
    y = torch.randint(0,3,(2,128,6)).float()
    z = torch.stack([m.features(x[:1,:135])[0].new_zeros((150,25)),m.features(x[1:])[0]])
    z[0,:135] = m.features(x[:1,:135])[0]
    ends = np.array([7,29])
    pred = m.infer(model,z,y,ends)
    z[0,135:] = 20.
    np.testing.assert_array_equal(pred,m.infer(model,z,y,ends))
    np.testing.assert_allclose(pred[:,:7],.5,atol=1.e-7)
    for block in np.split(pred,ends[:-1],axis=1):
        np.testing.assert_allclose(block.mean(1),.5,atol=1.e-12)
    assert np.isfinite(pred).all()
