import numpy as np
import pytest

from scripts.repeat_percentile_regret import optimize, fit


def test_equal_opposite_studies_share_mass():
    gram = np.array([np.diag([0., .3]), np.diag([.3, 0.])])
    w, mass, gap = optimize(gram, np.array([.5, .5]))
    np.testing.assert_allclose(w, [.5, .5], atol=1e-10)
    np.testing.assert_allclose(mass, [.5, .5], atol=1e-10)
    assert gap < 1e-10


def test_against_exhaustive_minimax_line():
    rng = np.random.default_rng(42)
    residuals = rng.normal(size=(5, 25, 2))*.15
    gram = residuals.transpose(0, 2, 1) @ residuals / 25
    base = np.array([.75, .25])
    w, mass, gap = optimize(gram, base)
    assert gap < 1.e-9 and mass.min() >= 0
    np.testing.assert_allclose(mass.sum(), 1.)
    grid = np.linspace(-1, 2, 30001)
    vectors = np.column_stack([grid, 1-grid])
    baseline = base @ gram @ base
    regrets = np.einsum('mi,sij,mj->ms', vectors, gram, vectors)-baseline
    objective = regrets.max(1)+1.e-6*(vectors**2).sum(1)
    np.testing.assert_allclose(w, vectors[objective.argmin()], atol=.00011, rtol=0.)


def test_held_gram_cannot_change_coefficients():
    rng = np.random.default_rng(9)
    rows = rng.normal(size=(6, 40, 61))
    gram = rows.transpose(0, 2, 1) @ rows / 400
    first = fit(dict(enumerate(gram)), 3)
    gram[3] = np.nan
    second = fit(dict(enumerate(gram)), 3)
    for k in first:
        w, mass, gap = first[k]
        np.testing.assert_array_equal(w, second[k][0])
        assert abs(w.sum()-1) < 1e-10 and len(w) == 61
        assert mass.shape == (5,) and (gap is None or gap < 1e-9)
    assert np.count_nonzero(first['regret_no_update'][0][-2:]) == 0
    assert np.count_nonzero(first['regret_recent'][0][:40]) == 0
    with pytest.raises(ValueError):
        fit(dict(enumerate(gram)), 0)
