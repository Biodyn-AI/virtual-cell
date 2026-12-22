import numpy as np
import torch

from scripts import systems_cd4_populations as m


def test_sampling_alignment_and_nonoverlapping_label_columns():
    bank = m.load()
    original = m.sources.load()
    for seed in [42,5952,6952,7952]:
        x,y,a = m.draw(np.random.default_rng(seed),bank)
        first,cd4 = m.sources.draw(np.random.default_rng(seed),original)
        np.testing.assert_array_equal(x,first)
        np.testing.assert_array_equal(y,cd4)
        assert a.shape==(6,256,4)
        assert all(not np.array_equal(a[:,:,j],y) for j in range(4))


def test_ties_and_pattern_marginals():
    counts = torch.ones(3,8,4)
    counts[0,:,0] = torch.arange(8)
    counts[1,:5,3] = 0
    p = m.assignments(counts)
    torch.testing.assert_close(p.sum(2),torch.ones_like(counts[:,:,0]))
    bits = ((torch.arange(16)[:,None]>>torch.arange(4))%2).float()
    high = p@bits
    torch.testing.assert_close(high.mean(1),torch.tensor([[.25,.25,.25,.5]]).expand(3,4))
    torch.testing.assert_close(high[0,:,0],torch.tensor([0.,0.,0.,0.,0.,0.,1.,1.]))
    torch.testing.assert_close(high[1,:5,3],torch.full((5,),.2))
    torch.testing.assert_close(m.assignments(2*counts+5),p)


def test_weighted_centres_ignore_padding():
    torch.manual_seed(4)
    h = torch.randn(3,19,7)
    p = torch.randn(3,19,16).softmax(2)
    mask = torch.arange(19)[None,:]<torch.tensor([12,16,19])[:,None]
    obtained = m.contrast(h,p,mask)
    for i,n in enumerate([12,16,19]):
        z = h[i,:n]
        groups = []
        for weights in p[i,:n].T:
            groups.append(((weights[:,None]*z).sum(0)+8*z.mean(0))/(weights.sum()+8))
        torch.testing.assert_close(obtained[i,:n],z-p[i,:n]@torch.stack(groups))


def test_cells_can_move_without_changing_predictions_and_weights_have_gradients():
    torch.manual_seed(42)
    model = m.Populations()
    z = torch.randn(3,40,30)
    ref = torch.randint(0,8,(3,16)).float()
    perm = torch.randperm(16)
    valid = torch.ones(3,40,dtype=torch.bool)
    starts = torch.cat([z[:,perm],z[:,16:],torch.randn(3,11,30)],1)
    extended = torch.cat([valid,torch.zeros(3,11,dtype=torch.bool)],1)
    pred,prob = model(z,ref,valid,False)
    new,_ = model(starts,ref[:,perm],extended,False)
    torch.testing.assert_close(pred,new[:,:24],rtol=0.,atol=2.e-6)
    torch.testing.assert_close(model(z,ref,valid,True)[0][:,:,2],torch.full((3,24),1/16))
    pred.square().sum().backward()
    assert prob.shape==(3,40,16)
    assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())
