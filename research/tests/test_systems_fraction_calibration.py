"""Study 842. Verify the cross-laboratory historical transfer module."""
import numpy as np
import pytest
from vhcell import systems_fraction_calibration as model


def test_dictionary_handles_missing_genes_and_disjoint_sources():
    axis = np.arange(6)
    d = np.arange(6.)[:, None]
    gap = np.ones_like(d)
    source = model.signature(axis, d, gap, d * 2, size=7)
    np.testing.assert_array_equal(source[6], [0., 0., 0.])
    np.testing.assert_allclose(source[axis], np.c_[d, gap, 2*d])
    with pytest.raises(ValueError):
        model.signature(axis % 4, d, gap, d, size=7)


@pytest.mark.parametrize('r', [2, 3, 4, 5])
def test_other_indices_cannot_change_features_at_zero(r):
    rng = np.random.default_rng(r)
    vis = rng.poisson(17, size=(r, 160, 3)).astype(float)
    vis[:, :3] = 0.
    groups = np.arange(160) % 4
    history = rng.normal(size=(160, 7, 3))
    pred = rng.normal(size=(160, r, 2))
    x = model.features(vis, groups, .1, pred, history)
    vis[1:, groups == 0] += 300.
    pred[groups == 0, 1:] += 900.
    y = model.features(vis, groups, .1, pred, history)
    np.testing.assert_array_equal(x[groups == 0, 0], y[groups == 0, 0])
    assert np.isfinite(x).all()
    assert x.shape[:2] == (160, r)


def test_known_projections_in_noiseless_case():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 4))
    weights = np.array([3., 1., 0., -1.])
    keep = np.arange(90) < 60
    pred = model.project(x, keep, x[keep] @ weights, penalty=0.)
    np.testing.assert_allclose(pred, x[~keep] @ weights, atol=1e-10)
    np.testing.assert_allclose(model.project(x * 0, keep, np.zeros(60)), 0.)


@pytest.mark.parametrize('r', [2, 3, 4])
def test_history_only_matches_prior(r):
    from scripts import systems_fraction_history as history
    from vhcell import systems_polysome_coupling as m
    rng = np.random.default_rng(r)
    vis = rng.poisson(17, size=(r, 60, 3)).astype(float)
    groups = np.arange(60) % 4
    bio = rng.normal(size=(60, 8))
    priors = tuple(rng.normal(size=(60, 4)) for i in range(5))
    pair = history.historical_pair(vis, groups, .1, bio, priors)
    if r < 4:
        expected = m.fold(vis, groups, 0, .1, bio, priors)[0][:, :, 1:3]
        np.testing.assert_array_equal(pair[groups == 0], expected)
    else:
        vis[1:, groups == 0] += 300.
        b = history.historical_pair(vis, groups, .1, bio, priors)
        np.testing.assert_array_equal(pair[groups == 0, 0], b[groups == 0, 0])

def test_exclude_related_contrasts_and_independent_reference():
    from scripts import systems_fraction_history as source
    assert source.lab('MontrealC') == source.lab('MontrealD')
    assert source.lab('serum_Karolinska') == source.lab('drug_Karolinska')
    assert source.lab('NYU') != source.lab('Brown')
    sig = {name:np.zeros((5, 3)) + j for j, name in enumerate(
        ['NYU', 'MontrealC', 'MontrealD', 'Brown', 'oxygen_Karolinska'])}
    selected = source.library(sig, ['MontrealC','NYU'])
    np.testing.assert_array_equal(selected[0, :, 0], [3, 4])


def test_calibrated_rule_and_strong_controls():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 16))
    x[:, 12] = .7
    x[:, 13:15] = [.4, .5]
    fitted = model.learn(x, rng.normal(size=90), np.ones(90))
    outputs = model.predict(x.reshape(30, 3, 16), fitted)
    assert outputs.shape == (30, 3, len(model.METHODS))
    assert np.isfinite(outputs).all()
    np.testing.assert_array_equal(outputs[:, :, 1], x[:, 2].reshape(30, 3))
    expected = []
    for row in x:
        d, g = row[:2]
        rho, spread, amp = row[12:15]
        noise = amp**2 * (1-rho)
        h = noise**2 / (noise**2 + .26**2)
        b = .5/(1+(spread/.515)**6) + .22*h
        expected.append((.975 - .51*h + .02*rho)*d + b*g + .18*(1-rho)*row[10]
                        + rho*b*(.62*row[11] - .72*row[9]))
    np.testing.assert_allclose(outputs[..., 0].ravel(), expected)
    x[:, 12] = -1.
    np.testing.assert_array_equal(model.predict(x, fitted)[:, 0], np.zeros(len(x)))
