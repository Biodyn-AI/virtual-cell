import numpy as np
import pytest
from scipy.stats import rankdata

from scripts.repeat_percentile_cell_weights import (
    BASE, EXPERTS, PUBLIC, components, fit, local_stats, products,
)


def sample():
    rng = np.random.default_rng(42)
    x = rng.poisson(3, (128, 6))
    y = rng.poisson(2, (128, 6))
    q = rng.poisson(3, (17, 6))
    p = rng.random((len(BASE), len(q), 6))
    return x, y, q, p


def test_local_features_match_direct_weighted_sums_and_tied_pairs():
    x,y,q,_ = sample()
    raw = local_stats(x,y,q)
    logged = np.log1p(x)
    for i in [3,11]:
        d = (np.log1p(q[i])-logged)/np.maximum(.15, logged.std(0))
        w = np.exp(-np.sum(d*d,1)/4)
        mass = np.log1p(w.sum())
        w /= w.sum()
        for j in range(6):
            r = (rankdata(y[:,j])-.5)/128
            mu = w @ r
            tied = w @ (y[:,j,None] == y[None,:,j]) @ w
            expected = [mass,np.linalg.norm(w),mu,np.sqrt(w @ (r-mu)**2),tied]
            np.testing.assert_allclose(raw[i,j],expected,atol=1.e-12,rtol=0.)


def test_cells_and_references_are_exchangeable_and_terms_centered():
    x,y,q,p = sample()
    rng = np.random.default_rng(99)
    idx, refs = rng.permutation(len(q)), rng.permutation(128)
    a = components(p,BASE,local_stats(x,y,q))
    b = components(p[:,idx],BASE,local_stats(x[refs],y[refs],q[idx]))
    assert len(EXPERTS)==12 and len(BASE)==71 and a.shape==(len(q),6,181)
    np.testing.assert_allclose(a[idx],b,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(a[:,:,71:].mean(0),0.,atol=1.e-14)
    shuffled = components(p,BASE,local_stats(x,y,q),permutation=idx)
    assert np.array_equal(a[:,:,:71],shuffled[:,:,:71])
    assert not np.array_equal(a[:,:,71:],shuffled[:,:,71:])


def test_public_model_rejects_replaced_experts_and_duplicate_shuffle():
    x,y,q,p = sample()
    local = local_stats(x,y,q)
    assert components(p[:22],PUBLIC,local).shape==(17,6,232)
    with pytest.raises(ValueError):
        components(p[:22],PUBLIC[:-1]+['context96'],local)
    with pytest.raises(ValueError):
        components(p,BASE,local,permutation=np.zeros(17,dtype=int))


def test_solution_satisfies_normal_equations_and_ignores_receiving_site():
    x,y,q,p = sample()
    a = components(p,BASE,local_stats(x,y,q))
    rng = np.random.default_rng(37)
    g = products(a,rng.random((len(q),6)),71)
    w = fit({'site':g,'a':g,'b':g},'site',71)
    altered = fit({'site':np.full_like(g,np.nan),'a':g,'b':g},'site',71)
    np.testing.assert_array_equal(w,altered)
    assert np.isclose(w[:71].sum(),1.)
    derivative = g @ w + w*np.r_[np.full(71,1.e-6),np.full(110,1.e-4)]
    np.testing.assert_allclose(derivative[:71],derivative[0],atol=1.e-12)
    np.testing.assert_allclose(derivative[71:],0.,atol=1.e-12)


def test_tied_and_extreme_examples_are_finite():
    x,y,q,p = sample()
    x[:]=y[:]=0
    q[-1]=10**8
    raw = local_stats(x,y,q)
    np.testing.assert_allclose(raw[:,:,2:],np.broadcast_to([.5,0.,1.],raw[:,:,2:].shape),atol=1.e-12)
    assert np.isfinite(components(p,BASE,raw)).all()
    with pytest.raises(ValueError):
        local_stats(x[:-1],y,q)
