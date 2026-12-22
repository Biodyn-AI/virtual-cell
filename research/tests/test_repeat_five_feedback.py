import numpy as np
import pytest

from scripts.repeat_five_feedback import covariates, transfer, select, fits, METHODS


def test_features_centered_within_blocks_and_independent_of_other_markers():
    rng = np.random.default_rng(42)
    x = rng.integers(10, size=(3,4,32,5))
    p = rng.random((3,4,32,6))
    features = covariates(x,p)
    assert [z.shape[-1] for z in features]==[5,5,6,21]
    for z in features:
        np.testing.assert_allclose(z.mean(-2),0.,atol=2e-14)
    direct = covariates(x[1,2],p[1,2])
    for a,b in zip(features,direct,strict=True):
        np.testing.assert_allclose(a[1,2],b,atol=2e-14)
    np.testing.assert_allclose(features[2],6*(p-p.mean(-2,keepdims=True)))
    z = features[2][...,0]*features[2][...,1]
    np.testing.assert_allclose(features[-1][...,1],z-z.mean(-1,keepdims=True),atol=2e-14)


def test_other_participants_only_and_literal_reference_regression():
    rng = np.random.default_rng(93)
    x = rng.normal(size=(4,4,32,8))
    errors = rng.normal(size=(4,4,32,6))
    local, peers = transfer(x,errors)
    for i in range(len(x)):
        for mask,coef in (([i],local[i]),(np.flatnonzero(np.arange(4)!=i),peers[i])):
            design = x[mask].reshape(-1,8)
            y = errors[mask].reshape(-1,6)
            a = np.vstack([design,np.sqrt(.25*len(y))*np.eye(8)])
            target = np.vstack([y,np.zeros((8,6))])
            np.testing.assert_allclose(np.linalg.lstsq(a,target,rcond=None)[0],coef,atol=3e-14)
    errors[0] += 5.
    revised,other = transfer(x,errors)
    np.testing.assert_allclose(other[0],peers[0],atol=3e-14)
    np.testing.assert_array_equal(revised[1:],local[1:])
    assert np.max(abs(revised[0]-local[0]))>1e-4


def test_exclude_all_prior_calibrated_weights():
    from scripts.repeat_five_stack import METHODS as calibrated
    names = ['constant']+list(calibrated)+['x','y']
    ids,eligible = select(names)
    assert eligible == ['constant','x','y']
    assert [names[i] for i in ids]==eligible
    with pytest.raises(ValueError):
        select(names+['ordinary'])
    with pytest.raises(ValueError):
        select(names[:-3])


def test_excluded_site_and_column_ablations():
    rng = np.random.default_rng(24)
    matrices = {k:rng.normal(size=(400,41)) for k in range(3)}
    grams = {k:x.T@x/400 for k,x in matrices.items()}
    coefs = fits(grams,exclude=1)
    assert tuple(coefs)==METHODS and len(coefs)==7
    grams[1][:] = np.nan
    revised = fits(grams,exclude=1)
    for key in coefs:
        np.testing.assert_array_equal(coefs[key],revised[key])
    assert np.count_nonzero(coefs['main'][4:])==0
    assert np.count_nonzero(coefs['no_errors'][24:])==0
    assert np.count_nonzero(coefs['own_errors'][28:])==0
    assert np.count_nonzero(coefs['peer_errors'][24:28])==0
    assert np.count_nonzero(coefs['visible_errors'][[26,27,30,31]])==0
    assert np.count_nonzero(coefs['rotated_errors'][24:32])==0
    assert np.count_nonzero(coefs['feedback'][32:])==0
    x = np.vstack([matrices[0],matrices[2]])
    d = np.sqrt(len(x)*np.array([.00001]*4+[.0003]*20+[.0001]*8))
    explicit = np.linalg.lstsq(np.vstack([x[:,:32],np.diag(d)]),
                               np.r_[x[:,-1],np.zeros(32)],rcond=None)[0]
    np.testing.assert_allclose(coefs['feedback'][:32],explicit,atol=1e-12)


def test_full_design_preserves_query_order_and_ignores_parent_stacks():
    from scripts.repeat_five_feedback import prepare
    from scripts.repeat_five_stack import METHODS as calibrated
    from scripts.repeat_five_rotations import METHODS as heads
    rng = np.random.default_rng(42)
    names = ['constant',*heads,'extra_8','forest_8','direct_kernel',*calibrated]
    x = rng.integers(30,size=(3,128,5))
    y = rng.integers(20,size=(3,128,6))
    held = rng.random((3,6,128,6))
    targets = rng.random((3,128,6))
    queries = [rng.integers(10,size=(n,5)) for n in (41,42,45)]
    forecasts = [rng.random((len(names),len(q),6)) for q in queries]
    for p in forecasts:
        p[0] = .5
    initial = list(prepare(names,forecasts,x,y,queries,held,targets))
    for p in forecasts:
        p[-7:] = np.nan
    altered = list(prepare(names,[p[:,::-1] for p in forecasts],x,y,
                          [q[::-1] for q in queries],held,targets))
    for original,other in zip(initial,altered,strict=True):
        assert original.shape[1:]==(6,70)
        np.testing.assert_allclose(original,other[::-1],atol=2e-12)
        np.testing.assert_allclose(original[:,:,54:].mean(0),0.,atol=2e-13)
        assert np.max(abs(original[:,:,54:62]-original[:,:,62:]))>1e-4
