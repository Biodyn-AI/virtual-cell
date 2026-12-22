"""Verify independent constrained regression and the nested marker validation loop."""
import numpy as np
import pytest

from scripts.repeat_percentile_shrinkage import PENALTIES, fit


def history():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 6, 25, 68))
    return dict(enumerate(x.transpose(0, 1, 3, 2) @ x / 25))


def test_penalized_solutions_and_scores_exclude_both_validation_cohorts():
    source = history()
    source[5][:] = np.nan
    w, scores = fit(source, 5)
    assert list(w) == ['independent_markers', 'individual_penalties', 'shrinkage']
    assert scores.shape == (5, len(PENALTIES), 6)
    assert np.isfinite(scores).all()
    for weights in w.values():
        np.testing.assert_allclose(weights.sum(1), 1., atol=1e-10, rtol=0.)
    # Explicitly solve for marker 2 with source 0 held out of both stages.
    def kkt(gram, rhs):
        mat = np.ones((69, 69))
        mat[:-1, :-1] = gram
        mat[-1, -1] = 0.
        return np.linalg.solve(mat, np.r_[rhs, 1.])[:-1]
    training = np.mean([source[i] for i in [1, 2, 3, 4]], axis=0)
    common = kkt(training.mean(0)+1e-6*np.eye(68), np.zeros(68))
    for j, penalty in enumerate(PENALTIES):
        b = common if np.isinf(penalty) else kkt(
            training[2]+(penalty+1e-6)*np.eye(68), penalty*common)
        assert scores[0, j, 2] == pytest.approx(b @ source[0][2] @ b, abs=1.e-9)
    source[5].fill(0.)
    second, other = fit(source, 5)
    np.testing.assert_array_equal(other, scores)
    for k in w:
        np.testing.assert_array_equal(w[k], second[k])


def test_repeated_markers_recover_the_same_fit_and_invalid_inputs_fail():
    source = history()
    for g in source.values():
        g[:] = g[0]
    w, _ = fit(source, 0)
    for weights in w.values():
        np.testing.assert_allclose(weights, w['shrinkage'], atol=1e-9, rtol=0.)
    with pytest.raises(ValueError):
        fit(source, 17)
    source[1][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fit(source, 0)
