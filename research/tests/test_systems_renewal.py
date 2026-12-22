from dataclasses import replace

import numpy as np
from scipy import sparse
import pytest

from vhcell.systems_translation import Clocks
from vhcell.systems_protein_rates import renew
from vhcell.systems_renewal import (contexts, fit_contexts, private, compartments, predict,
                                   infer, candidate, renew_bank)


def fixture(n=60):
    rng = np.random.default_rng(126)
    groups = tuple(sparse.csr_matrix(rng.choice([-1.,0.,1.],size=(n,8))) for _ in range(3))
    pairs = sparse.csr_matrix((np.ones(n),(np.arange(n),np.arange(n)^1)),shape=(n,n))
    clock = Clocks(np.full(n,10.),np.full(n,240.),np.full(n,1200.),np.ones(n))
    return np.arange(n)%5,(*groups,pairs),rng.normal(size=n),clock


def test_cross_chromosome_operator_signed_and_neutral_pseudocount():
    gene = np.array([4.,1.,-2.,-3.])
    chrom = np.array([1,1,2,3])
    incidence = sparse.csr_matrix([[1.,0.],[-1.,0.],[1.,0.],[-1.,0.]])
    partners = sparse.csr_matrix([[0.,.5,.5,0.],[.5,0.,0.,.5],[1.,0.,0.,0.],[0.,1.,0.,0.]])
    x = contexts(gene,chrom,(incidence,incidence,incidence,partners))
    # Clipping to two makes the opposite-signed inputs cancel.
    np.testing.assert_allclose(x[:2,0],[0.,0.])
    np.testing.assert_allclose(x[:,3],[-2.,-2.,2.,1.])
    gene[3] = np.nan
    altered = contexts(gene,chrom,(incidence,incidence,incidence,partners))
    np.testing.assert_allclose(altered[:2,0],[-1.,1.])
    assert altered[1,3]==0.


def test_ridge_never_sees_held_chromosome_in_either_step():
    chrom,graphs,z,_ = fixture()
    same = chrom==1
    rest = z.copy()
    rest[same] += 19.
    x = fit_contexts(z,chrom,graphs)
    y = fit_contexts(rest,chrom,graphs)
    for k in x:
        np.testing.assert_allclose(x[k][same],y[k][same],atol=1.e-12)
    assert np.max(abs(x['shared']))>0


def test_private_symmetry_and_central_shrinkage():
    z = np.r_[np.linspace(-.15,.15,200),-3.,3.,np.nan]
    known = np.zeros(len(z),bool)
    gain = private(z,known,.8)
    np.testing.assert_allclose(gain,-private(-z,known,.8),atol=1.e-12)
    assert gain[-1]==0. and 2.8<gain[-2]<3.
    assert 0<gain[150]/z[150]<gain[-2]/3
    assert np.all(private(np.zeros(10),np.ones(10,bool),.8)==0.)


def test_pool_routing_conserves_synthesis_at_equal_loss():
    _,graphs,z,c = fixture(12)
    q = np.full(len(z),.45)
    a = compartments(z,c,q,graphs[-1],720.,512,extra=0.)
    b = compartments(z,c,q,graphs[-1],720.,512)
    direct = renew(z,c,q,720.,order=192)
    np.testing.assert_allclose(a['total'],a['unrouted'],atol=1e-12)
    np.testing.assert_allclose(a['unrouted'],direct,atol=1e-6)
    assert np.all(b['total']<=a['total']+1e-13)
    assert np.any(b['total']>b['retained'])
    np.testing.assert_allclose(b['total'],b['retained']+b['provisional'])


def test_steady_state_and_midpoint_convergence():
    _,graphs,z,c = fixture(16)
    q = np.full(len(z),.45)
    empty = sparse.csr_matrix(graphs[-1].shape)
    out = compartments(0*z,c,q,graphs[-1],1440.,32)
    np.testing.assert_allclose(out['total'],1.)
    np.testing.assert_allclose(out['provisional'],0.)
    a = predict(z,c,q,empty,128)
    b = predict(z,c,q,empty,512)
    d = predict(z,c,q,empty,1024)
    assert np.max(abs(a-b))>np.max(abs(b-d))
    assert np.max(abs(b-d))<2.e-6
    with pytest.raises(ValueError):
        predict(z,replace(c,protein=-c.protein),q,empty,32)


def test_missing_and_zeroed_predictions():
    chrom,graphs,z,c = fixture(24)
    z[::4] = np.nan
    valid = np.isfinite(z)
    known = np.arange(len(z))%2==0
    q = np.full(len(z),.45)
    inferred = infer(z,chrom,graphs,known)
    assert all((curve[~valid]==0.).all() for curve in inferred.values())
    got = candidate(inferred['posterior'],valid,c,q,graphs[-1],48)
    assert np.median(got[valid])==pytest.approx(0.,abs=1.e-12)
    controls = renew_bank(z,inferred,c,c,q,graphs[-1],np.ones(len(z)),48)
    assert len(controls)>=45
    np.testing.assert_allclose(controls['renewal'],got,atol=1.e-12)
    assert all(np.isfinite(v).all() and (v[~valid]==0.).all() for v in controls.values())
