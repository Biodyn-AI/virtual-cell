"""Synthetic tests of the cross-index calibration and held chromosome boundary."""
import numpy as np
import pytest
from scipy import sparse
from vhcell import systems_polysome_coupling as m


def example(r):
    rng = np.random.default_rng(283)
    n = 160
    groups = np.arange(n) % 4
    visible = rng.poisson(25, size=(r,n,3)).astype(float)
    visible[:, 0] = 0.
    bio = rng.normal(size=(n, 8))
    sparse_maps = [sparse.csr_matrix(rng.integers(-1, 2, size=(n, 4))) for _ in range(3)]
    refs = (*sparse_maps, rng.normal(size=(n, 10)), rng.normal(size=(n, 8)))
    return groups, visible, bio, refs


def test_constant_gap_and_consistent_relation():
    gap = np.tile(np.arange(-10., 11.)[:, None], (1, 3))
    assert m.coefficient(-.5 * gap, gap) == pytest.approx(.5 / 1.05)
    assert m.coefficient(-5 * gap, gap) == 1.
    assert m.coefficient(gap, gap) == 0.
    assert m.coefficient(gap, gap * 0.) == 0.
    assert m.coefficient(gap + 1., gap + 10.) == 0.


def test_distinct_index_pairs_and_stabilizer():
    g = np.array([[-1., -2., -1.], [1., 2., 1.], [-1., 1., 1.], [1., -1., -1.]])
    d = -.3 * g
    x = sum(g[:, i] @ d[:, j] for i in range(3) for j in range(3) if i!=j) / 6
    v = sum(g[:, i] @ g[:, j] for i in range(3) for j in range(3) if i!=j) / 6
    w = np.sum(g*g) / 3
    assert m.coefficient(d, g) == pytest.approx(-x / (max(v, 0.) + .05*w))
    assert m.coefficient(d, g, within=True) == pytest.approx(.3 / 1.05)
    with pytest.raises(ValueError):
        m.coefficient(d[:, :1], g[:, :1])


@pytest.mark.parametrize('r', [2, 3, 5])
def test_one_query_only_and_direct_coordinates(r):
    groups, raw, bio, priors = example(r)
    estimates, info = m.fold(raw, groups, 2, .1, bio, priors)
    altered = raw.copy()
    altered[1:, groups == 2] += 5000
    check, next_info = m.fold(altered, groups, 2, .1, bio, priors)
    assert info == next_info and 0 <= info['cross'] <= 1
    assert estimates.shape == (40, r, 6)
    np.testing.assert_array_equal(estimates[:, 0], check[:, 0])
    diff = np.abs(estimates[:, :, 0] - estimates[:, :, 3])
    assert (diff <= .5 * np.abs(estimates[:, :, 3]) + 1e-14).all()


def test_turning_correction_off_when_all_gap_covariances_are_zero():
    groups, raw, bio, priors = example(2)
    raw[:, :, 1] = raw[:, :, 0]
    estimates, info = m.fold(raw, groups, 2, .1, bio, priors)
    assert info['cross'] == 0.
    # This identity requires no correction in the inner projection folds as well.
    np.testing.assert_array_equal(estimates[:, :, 0], estimates[:, :, 1])
    np.testing.assert_array_equal(estimates[:, :, 0], estimates[:, :, 2])


def test_inner_label_exclusion_and_strict_shape():
    groups, visible, bio, priors = example(3)
    g = (visible[:, :, 0] - visible[:, :, 1]).T
    d = (visible[:, :, 2] - visible[:, :, 0]).T
    x = m.context(d, g, groups, 3, priors)['cross']
    d[groups == 3] *= -400
    np.testing.assert_equal(x, m.context(d, g, groups, 3, priors)['cross'])
    g[groups == 1] += 250.
    np.testing.assert_equal(x[groups==1], m.context(d, g, groups, 3, priors)['cross'][groups==1])
    with pytest.raises(ValueError):
        m.fold(visible[:, :, :2], groups, 3, 1., bio, priors)


def test_issue_input_boundaries_and_retention():
    from scripts import systems_polysome_coupling as trial
    groups, raw, bio, priors = example(2)
    predicted, rates = trial.estimates(raw, groups, .1, bio, priors)
    assert predicted.shape == (len(groups), 2, 6)
    assert len(rates) == 4 and np.isfinite(predicted).all()
    assert len(trial.LABELS) == len(set(trial.LABELS)) == 34
    assert len(trial.studies.roster(trial.LABELS)) == 1717
    assert trial.LABELS[:28] == trial.studies.LABELS
    assert m.NOMINEE not in trial.EXTRA
