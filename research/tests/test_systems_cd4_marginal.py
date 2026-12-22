import numpy as np
import torch

from scripts import systems_cd4_marginal as m


def test_tied_positives_spread_over_bins_and_exact_mass():
    y = torch.tensor([[2.,2.,1.,0.,4.],[0.]*5,[3.]*5])
    truth = torch.zeros(3,5,13)
    truth[0,:2,4:10] = 1/6
    truth[0,2,1:4] = 1/3
    truth[0,3,0] = 1
    truth[0,4,10:] = 1/3
    truth[1,:,0] = 1
    truth[2,:,1:] = 1/12
    torch.testing.assert_close(m.bins(y),truth)
    torch.testing.assert_close(m.bins(y).sum(2),torch.ones_like(y))
    torch.testing.assert_close(m.parts(truth)[:,:,0],m.shared.ranks(y[:,:,None])[:,:,0])


def test_pair_comparisons_against_brute_force_with_ties():
    probs = torch.randn(4,17,13,dtype=torch.double).softmax(-1)
    compare = .5+.5*torch.sign(torch.arange(13)[:,None]-torch.arange(13)).double()
    expected = (probs@compare@probs.mT).mean(2)
    estimate,p,order = m.parts(probs).unbind(2)
    torch.testing.assert_close(estimate,expected)
    torch.testing.assert_close(p,1-probs[:,:,0])
    torch.testing.assert_close(.5+.5*(p-p.mean(1,keepdim=True))+order,estimate)
    torch.testing.assert_close(estimate.mean(1),torch.full((4,),.5,dtype=torch.double))


def test_joint_update_equals_full_normal_equations():
    torch.manual_seed(130)
    x,q,t = [torch.randn(*dims,dtype=torch.double) for dims in ((4,13,6),(4,9,6),(4,13,13))]
    design = torch.column_stack([x.flatten(0,1),torch.block_diag(*x)])
    penalty = torch.diag(torch.tensor([2.]*6+[8.]*24,dtype=torch.double))
    coef = torch.linalg.solve(design.T@design+penalty,design.T@t.flatten(0,1))
    torch.testing.assert_close(m.update(x,q,t),q@(coef[None,:6]+coef[6:].reshape(4,6,13)))


def test_offset_preserves_positive_ratios_and_matches_mean():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(90,13))*4
    for target in [.0001,.15,.8,.99999]:
        terms,shift = m.adjust(values,target)
        assert abs(terms[:,1].mean()-target)<1.e-12
        z = values.copy()
        z[:,1:] += shift
        expected = m.parts(torch.as_tensor(z).softmax(1)[None])[0].numpy()
        np.testing.assert_allclose(terms,expected,rtol=0.,atol=2.e-15)
    terms,shift = m.adjust(values,1.)
    np.testing.assert_allclose(terms[:,1],1.)
    assert np.isfinite(shift)


def test_masked_forward_and_query_permutation():
    torch.manual_seed(42)
    net = m.Distribution()
    x = torch.randn(3,24,30)
    ref = torch.randint(0,7,(3,16)).float()
    out = net(x,ref)
    other = net(torch.cat([x,torch.randn(3,12,30)],dim=1),ref)
    torch.testing.assert_close(out,other[:,:8])
    order = torch.randperm(16)
    q = torch.randperm(8)
    torch.testing.assert_close(out[:,q],net(x[:,torch.cat([order,q+16])],ref[:,order]))
    loss = m.objective(out,torch.zeros((3,8)))
    loss.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
