"""Synthetic checks of reference variability, posterior moments and translation."""
from dataclasses import replace
import numpy as np
import pytest
from scipy import sparse
from vhcell import systems_reliability as m
from vhcell.systems_translation import Clocks


def fixture():
    rng = np.random.default_rng(998)
    y = rng.normal(size=300)*.45
    ref = np.arange(300)<150
    y[ref] *= .12
    y[260:270] = np.nan
    y[299] = 4.
    return y,ref,np.arange(300)%2==0


def test_spread_weight_and_restriction_do_not_use_invalid_genes():
    y,ref,known = fixture()
    value = m.posterior(y,np.zeros(300),known,ref)
    allgenes = m.posterior(y,np.zeros(300),known,np.ones(300,bool))
    assert 0<value['quality']<1 and allgenes['quality']==0
    assert value['quality']==pytest.approx(1.-(m.spread(y[ref])/m.spread(y[np.isfinite(y)]))**2)
    assert np.all(value['variance']>=0)
    assert np.all(value['variance'][~np.isfinite(y)]==0)
    assert value['mean'][-1]>3.
    shifted = m.posterior(y+12.,np.zeros(300),known,ref)
    np.testing.assert_allclose(value['mean'],shifted['mean'],atol=1.e-11)
    assert np.allclose(value['variance'],shifted['variance'])
    with pytest.raises(ValueError):
        m.posterior(y,np.zeros(300),known,np.arange(300)<90)


def test_gaussian_mixture_matches_conditioned_normal_exactly():
    x = np.array([-.5,0.,.8])
    mean,var = m.moments(x,.15,np.array([.45]))
    np.testing.assert_allclose(mean,.9*x)
    np.testing.assert_allclose(var,np.full(3,.9*.15**2))
    loc,w = m.nodes(mean,var)
    np.testing.assert_allclose(w@loc,mean,atol=1.e-15)
    np.testing.assert_allclose(w@(loc-mean)**2,var)
    with pytest.raises(ValueError):
        m.moments(x,0.)
    with pytest.raises(ValueError):
        m.nodes(x,-var)


def test_matching_preserves_counts_by_ruler_and_chromosome():
    y,ref,known = fixture()
    chrom = np.arange(300)%7
    mask = np.isfinite(y)
    choice = m.matched(ref,chrom,known,mask)
    np.testing.assert_array_equal(choice,m.matched(ref,chrom,known,mask))
    assert not np.array_equal(choice,ref)
    assert not choice[~mask].any()
    for c in np.unique(chrom):
        for state in (True,False):
            ids = mask&(known==state)&(chrom==c)
            assert choice[ids].sum()==ref[ids].sum()


def test_prediction_mixture_stock_identities_and_precision():
    y,ref,known = fixture()
    x = np.ones(300)
    c = Clocks(10.*x,240.*x,1440.*x,x)
    v = np.tile([300.,500.,2400.],100)
    z = np.zeros_like(y)
    empty = sparse.csr_matrix((300,300))
    flags = np.stack([ref]*4,1)
    args = (z,z,known,np.arange(300)%7,flags,c,v,v[::-1],x*.5,empty)
    bank,info,post = m.forecasts(y,*args,steps=32)
    assert info['quality']>0 and info['precision']<.001
    assert all(not a[~np.isfinite(y)].any() and np.isfinite(a).all() for a in bank.values())
    np.testing.assert_allclose(bank['reliability'],bank['unrouted'])
    w = np.sqrt(info['quality'])
    np.testing.assert_allclose(bank['reliability'],w*bank['responsive']+(1-w)*bank['conservative'])
    assert not np.allclose(bank['reliability'],bank['no_reference'])
    assert not np.allclose(bank['reliability'],bank['native_clock'])
    constant,_,_ = m.forecasts(z,*args,steps=16)
    for curve in constant.values():
        np.testing.assert_allclose(curve,0.,atol=1.e-12)
    varying = replace(c,rna=-x)
    with pytest.raises(ValueError):
        m.branch(post['mean'],post['variance'],np.isfinite(y),varying,x*.5,empty,10)
