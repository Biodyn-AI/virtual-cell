import numpy as np
import pytest
import torch

from scripts import systems_protein_marginals_net as m


def test_cdf_and_means_against_all_pairs():
    generator = torch.Generator().manual_seed(7)
    q = torch.rand((2,9,6,7),dtype=torch.float64,generator=generator).sort(-1).values
    mean,curves = m.transform(q,True)
    np.testing.assert_allclose(mean.mean(1),.5,atol=2.e-13,rtol=0.)
    # Directly integrate each pair of piecewise-uniform distributions.
    for b in range(2):
        for j in range(6):
            knots = np.c_[np.zeros(9),q[b,:,j],np.ones(9)]
            lo,hi = knots[:,:-1].ravel(),knots[:,1:].ravel()
            dis = knots[...,None]-lo
            cdf = np.clip(dis/(hi-lo),0.,1.).mean(-1)
            area = ((np.maximum(dis,0.)**2-np.maximum(knots[...,None]-hi,0.)**2)/(2*(hi-lo))).mean(-1)
            expected = (np.diff(area)/np.diff(knots)).mean(-1)
            np.testing.assert_allclose(curves[b,:,j],cdf[:,1:-1],atol=1.e-10)
            np.testing.assert_allclose(mean[b,:,j],expected,atol=1.e-10)
    projected,raw = m.transform(q,False)
    torch.testing.assert_close(projected,m.twin.center(q.sum(-1)/8)+.5)
    torch.testing.assert_close(raw,q)


def test_integrated_pinball_and_derivative():
    y = torch.tensor([[[2.],[1.],[2.],[2.]]],dtype=torch.double)
    curves = torch.linspace(.025,.975,28,dtype=torch.double).reshape(1,4,1,7)
    p = np.arange(1,8)/8
    for midpoint in (True,False):
        observed = m.pinball(curves,y,midpoint)
        errors = []
        for i,k in enumerate([1,0,1,1]):
            points = (.625 if k else .125) if midpoint else ((np.arange(10000)+.5)/10000*(.75 if k else .25)+k/4)
            err = np.atleast_1d(points)[:,None]-curves[0,i,0].numpy()
            errors.append(np.maximum(p*err,(p-1)*err).mean())
        assert float(observed)==pytest.approx(np.mean(errors),abs=1.e-9)
    z = torch.linspace(.02,.98,14,dtype=torch.double).reshape(1,2,1,7).requires_grad_()
    assert torch.autograd.gradcheck(lambda t:m.transform(t,True),z)


def test_network_scope_and_reordering():
    torch.manual_seed(4)
    rows = torch.rand((2,135,25))
    known = torch.rand(2,128,6)
    model = m.Network('balanced')
    q,start = model(rows,known)
    assert q.shape==(2,7,6,7) and start.shape==(2,7,6)
    assert (q.diff(dim=-1)>0).all() and (q>0).all() and (q<1).all()
    order = torch.randperm(128)
    new = torch.cat([rows[:,order],rows[:,128:].flip(1)],dim=1)
    reverse = model(new,known[:,order])[0]
    torch.testing.assert_close(q,reverse.flip(1),atol=1.e-5,rtol=1.e-5)
    with pytest.raises(Exception,match='Paired examples only'):
        model(rows,torch.rand(2,129,6))
    with pytest.raises(Exception,match='Unknown network'):
        m.Network('outcome')
