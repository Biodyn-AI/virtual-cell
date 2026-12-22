"""Cross-check a masked catalytic inference with an independent dense posterior."""
import numpy as np
from scipy import sparse
import pytest
from vhcell import systems_catalyst as s


def tiny():
    w = sparse.csr_matrix([[.5,0],[.5,0],[0,.5],[.5,0]])
    e = sparse.csr_matrix([[0.,0.],[0.,0.],[.5,0.],[0.,0.]])
    return s.layers(w,e,np.array([1,1,2,3]),np.array(['S','T','S','S']))


def test_irregular_interval_solution_and_shared_substrate():
    layers = tiny()
    k = s.kernel(np.array([0.,1.,3.]),2.)
    r = np.exp(-.5)
    lower = np.array([[1-r,0.],[(1-r)*r**2,1-r**2]])
    expected = lower@np.array([[1.,np.exp(-1.5/4)],[np.exp(-1.5/4),1.]])@lower.T
    np.testing.assert_allclose(k[1:,1:],expected)
    assert not k[0].any()
    assert layers['substrate'].shape==(4,3)
    np.testing.assert_allclose(layers['enzyme'].toarray()[2],[-.25,.25])
    f = sparse.hstack(list(layers.values())).toarray()
    assert np.linalg.eigvalsh(f@f.T).min()>0


def test_implicit_cg_agrees_with_dense_conditioning_and_addition():
    features = tiny()
    k = s.kernel(np.array([0.,2.,3.,5.]),2.)
    residual = np.array([[np.nan]*4,[.6,.13,np.nan,.3],[.2,np.nan,.5,np.nan],[0.,np.nan,.5,np.nan]])
    estimate,parts,enzymes,stats = s.condition(residual,k,features,.3)
    design = sparse.hstack(list(features.values())).toarray()
    cov = np.kron(k,design@design.T)
    ids = np.flatnonzero(np.isfinite(residual.ravel()))
    alpha = np.linalg.solve(cov[np.ix_(ids,ids)]+.09*np.eye(len(ids)),residual.ravel()[ids])
    target = cov[:,ids]@alpha
    np.testing.assert_allclose(estimate.ravel(),target,atol=1.e-8)
    np.testing.assert_allclose(sum(parts.values()),estimate,atol=1.e-9)
    np.testing.assert_allclose(parts['enzyme'],(features['enzyme']@enzymes.T).T,atol=1.e-9)
    assert stats['residual']<1.e-7 and not estimate[0].any()


def test_no_information_in_an_unrelated_unobserved_site_and_opposite_eraser():
    effects = dict(enzyme=sparse.csr_matrix([[1.,0.],[-1.,0.],[0.,1.]]))
    y = np.array([[np.nan]*3,[1.,np.nan,np.nan]])
    val,*_ = s.condition(y,np.diag([0.,1.]),effects,.5)
    np.testing.assert_allclose(val[1],[.8,-.8,0.])
    val,*_ = s.condition(y*0,np.diag([0.,1.]),effects,.5)
    assert not val.any()
    with pytest.raises(ValueError):
        s.condition(y,np.eye(2),effects,0.)
    with pytest.raises(ValueError):
        s.condition(np.full_like(y,np.nan),np.eye(2),effects,.5)
    with pytest.raises(ValueError):
        s.kernel([0,2,2],1.)


def test_simple_comparators_interpolate_only_observed_and_preserve_missing_scenarios():
    y = np.array([[np.nan]*4,[np.nan,1.,2.,np.nan],[.4,2.,np.nan,np.nan],[np.nan]*4])
    t = np.array([0.,1.,2.,3.])
    base = np.tile(t[:,None],(1,4))
    simple = s.simple(y,t,np.array([1,1,2,3]),np.array(['T','S','S','Y']),base)
    np.testing.assert_allclose(simple['direct_zero'][:,0],[0.,.2,.4,.4])
    np.testing.assert_allclose(simple['direct_zero'][:,2],[0.,2.,2.,2.])
    np.testing.assert_allclose(simple['direct_native'][:,3],base[:,3])
    np.testing.assert_allclose(simple['direct_residue'][:,3],simple['global_median'][:,3])
    np.testing.assert_allclose(simple['substrate_mean'][:,0],[0.,1.,1.2,1.2])
    np.testing.assert_allclose(simple['residue_median'][:,1],[0.,1.5,2.,2.])
