"""Independent arithmetic and information-boundary checks for study 719."""
import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import quad

from vhcell.systems_rna_filter import (
    TIMES, accumulate, neighbors, sample, design, fit, expand, MODES,
)


def fixture(n=32):
    rng = np.random.default_rng(719)
    q = dict(retained=np.full((4,n),8))
    for name in ('pair_log2fc','pair_mad','pair_variance','single_log2fc'):
        q[name] = rng.normal(size=(3,4,n,7)) * .2
        q[name][:,:,:,0] = 0.
    q['pair_variance'] **= 2
    q['pair_mad'] = abs(q['pair_mad'])
    q['pair_baseline'] = rng.uniform(4.,12.,size=(3,4,n))
    q['pair_log2fc'][:,:,0] = np.nan
    q['single_log2fc'][:,:,0] = np.nan
    q['retained'][:,0] = 0
    genes = rng.normal(size=(n,8))
    half = rng.uniform(5,400,n)
    nuclear = rng.normal(size=(n,6,3))
    graph = tuple(sparse.csr_matrix(rng.integers(-1,2,(n,7))) for _ in range(3))
    return q, (nuclear,genes,half,graph)


def test_disjoint_harvest():
    q,_ = fixture()
    x,y = sample(q,1)
    q['single_log2fc'][1] += 13
    for name in q:
        if name.startswith('pair_'):
            q[name][[0,2]] += 50
    changed,other = sample(q,1)
    for k in x:
        np.testing.assert_array_equal(x[k],changed[k])
    np.testing.assert_allclose(other,y+13)
    assert np.isnan(y[0]).all() and y.shape==(32,6)


def test_kinetic_response():
    x = np.arange(12).reshape(2,6)/6.-1.
    half = np.array([3.,490.])
    actual = accumulate(x,half)
    for i in range(len(x)):
        rate = np.log(2)/half[i]
        curve = np.r_[1.,np.exp2(x[i])]
        for j,t in enumerate(TIMES):
            def integrand(u):
                return np.interp(u,np.r_[0,TIMES],curve)*rate*np.exp(-rate*(t-u))
            expected = np.exp(-rate*t)+quad(integrand,0,t,points=TIMES[:j])[0]
            assert actual[i,j]==pytest.approx(np.log2(expected),abs=2.e-12)
    np.testing.assert_allclose(accumulate(x*0,half),0.,atol=1.e-14)


def test_network_self_exclusion_and_support():
    a = np.array([[1.,-1.,0.],[-1.,0.,1.],[0.,1.,0.],[0.,0.,0.]])
    z = np.array([[1.,np.nan],[3.,5.],[-2.,7.],[np.nan,8.]])
    num,den = a@a.T, abs(a)@abs(a.T)
    for m in (num,den):
        np.fill_diagonal(m,0.)
    support = den@np.isfinite(z)
    expected = np.divide(num@np.nan_to_num(z),support,
                         out=np.full_like(z,np.nan),where=support>0)
    actual = neighbors(sparse.csr_matrix(a),z)
    np.testing.assert_allclose(actual,expected,equal_nan=True)
    z[0] = 100
    np.testing.assert_array_equal(neighbors(sparse.csr_matrix(a),z)[0],actual[0])


@pytest.mark.parametrize('mode', ['no_introns','no_nuclear','no_local','no_peers'])
def test_omissions(mode):
    q,bio = fixture()
    x,_ = sample(q,0)
    base = design(x,*bio,mode)
    if mode=='no_introns':
        for name in x:
            x[name][1:] *= 5.
    elif mode=='no_nuclear':
        bio[0][:] += 1.
    elif mode=='no_local':
        bio[1][:] += 3.
        bio[2][:] *= 2.
    else:
        for matrix in bio[3]:
            matrix.data.fill(0)
    for left,right in zip(base,design(x,*bio,mode),strict=True):
        np.testing.assert_array_equal(left,right)


def test_mask_focal_only():
    q,bio = fixture()
    x,_ = sample(q,0)
    base = design(x,*bio,'no_exons')
    # Leave centered peer messages intact by changing uncertainty alone.
    x['variance'][0] += 30
    for left,right in zip(base,design(x,*bio,'no_exons'),strict=True):
        np.testing.assert_allclose(left,right,atol=1.e-12)


def test_split_and_repeatability():
    q,bio = fixture()
    x,y = sample(q,2)
    hold = np.arange(len(y))%4 == 2
    inputs = design(x,*bio,'filter')
    original = fit(inputs,y,hold,1,steps=4)
    y[hold] = -55.
    altered = fit(inputs,y,hold,1,steps=4)
    assert set(original)=={'filter','linear','equal','free'}
    for key in original:
        np.testing.assert_array_equal(original[key],altered[key])
        assert original[key].shape==(8,6)
        assert np.isfinite(original[key]).all()


def test_no_measurements():
    q,bio = fixture()
    x,_ = sample(q,1)
    x['log2fc'][:] = np.nan
    for mode in MODES:
        f,experts,mask = design(x,*bio,mode)
        assert np.isfinite(f).all() and np.isfinite(experts).all()
        assert mask.any(axis=-1).all()


def test_timing_and_continuation():
    anchors = np.arange(12.).reshape(2,6)
    time = np.array([0,5,20,40,60,120,240,480,1440,2880])
    reference = np.arange(20.).reshape(10,2)
    full = expand(anchors,time)
    assert full.shape==(10,2)
    np.testing.assert_array_equal(full[2:8],anchors.T)
    np.testing.assert_array_equal(full[0],0.)
    np.testing.assert_allclose(full[1],anchors[:,0]/4)
    np.testing.assert_array_equal(full[-1],anchors[:,-1])
    continued = expand(anchors,time,reference)
    np.testing.assert_array_equal(continued[:8],full[:8])
    np.testing.assert_array_equal(continued[-1],full[-1]+4.)
