import numpy as np
import pytest

from scripts import repeat_six_local as local


def test_correction_geometry_and_temperature_derivative():
    rng = np.random.default_rng(128)
    p = rng.dirichlet(np.ones(64), 100)
    q = rng.dirichlet(np.ones(64), 768)
    labels = rng.integers(64, size=96)
    terms = local.directions(p, q, labels)
    assert terms.shape == (3, 100, 64)
    np.testing.assert_allclose(terms.sum(-1), 0., atol=1e-14)
    np.testing.assert_allclose(terms[0], p-q.mean(0))
    def power(x):
        return p**x / (p**x).sum(1, keepdims=True)
    derivative = (power(1.00001)-power(.99999)) / .00002
    np.testing.assert_allclose(terms[1], derivative, atol=1e-10)
    np.testing.assert_allclose(terms[2,0]+q.mean(0), np.bincount(labels,minlength=64)/96)


def test_refit_matches_augmented_least_squares_and_stays_normalized():
    rng = np.random.default_rng(43)
    p = rng.dirichlet(np.ones(64), 128)
    q = rng.dirichlet(np.ones(64), 768)
    codes = rng.integers(64, size=128)
    terms = local.directions(p,q,codes)
    target = np.eye(64)[codes]-p
    fits = local.coefficients(terms, target)
    assert len(fits) == 7
    active = np.array([0,2])
    matrix = terms[active].reshape(2,-1).T
    augmented = np.vstack((matrix, np.diag(1 / (8*np.array([.35,.15])))))
    expected = np.linalg.lstsq(augmented, np.r_[target.ravel(),0.,0.],rcond=None)[0]
    np.testing.assert_allclose(fits['identity_mean'][active], expected, atol=1e-11)
    assert fits['identity_mean'][1] == 0.
    updated = local.correct(q, codes, fits)
    for result in updated.values():
        np.testing.assert_allclose(result.sum(1),1.,atol=1.e-12)
        assert result.min() >= 0.


def test_four_disjoint_folds_retain_only_selected_references(monkeypatch):
    x = np.zeros((128,7),dtype=int)
    x[:,0] = np.arange(128)
    y = np.tile(np.arange(128)[:,None], (1,6))
    query = np.full((768,7), 1000)
    query[:,4] = 0
    called = []
    def standin(state, refs, paired, inputs, cut):
        assert len(refs)==128 and len(inputs)==800
        np.testing.assert_array_equal(refs[:,0], paired[:,0])
        assert np.all(inputs[:768,0]==1000)
        validation = inputs[768:,0]
        assert not set(validation).intersection(refs[:,0]) and len(set(refs[:,0])) == 96
        called.extend(validation.tolist())
        return np.full((800,64), 1/64)
    monkeypatch.setattr(local, 'base', standin)
    folds = local.calibrate(None, dict(x=x,y=y,query=query))
    assert called == list(range(128))
    assert len(folds)==7 and all(np.isfinite(v).all() for v in folds.values())
    x[0,4]=2
    with pytest.raises(ValueError):
        local.calibrate(None, dict(x=x,y=y,query=query))
