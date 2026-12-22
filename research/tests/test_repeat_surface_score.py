import numpy as np
from scripts.repeat_surface_score import loss_table, envelope, permuted_scores, median_error, GRID


def test_pair_loss_and_reselection_on_identical_markers():
    y = np.array([[0, 4], [3, 5]])
    first = np.zeros((*y.shape, len(GRID) - 1))
    second = np.ones_like(first)
    scores = loss_table(np.stack([first, second]), y)
    expected = .25 * np.log1p(GRID[-1])
    np.testing.assert_allclose(scores[2], expected)
    # A model that loses in every resample after reselecting rivals.
    paired = np.array([[1., 0., 2.], [1., 2., 0.]])
    stats = envelope(paired, ['nominee', 'left', 'right'], 0, draws=2048)
    assert stats['gain'] == 0.
    assert stats['interval95'][1] <= 0
    assert stats['interval95'][0] == -1.


def test_distribution_error_and_permutations():
    y = np.array([[0, 4], [3, 5]])
    cdf = (y[..., None] <= GRID[:-1]).astype(float)
    forecast = np.stack([cdf, cdf[::-1], cdf])
    direct = loss_table(forecast, y, omit=1)
    assert len(direct) == 4
    assert direct[0] == direct[-1] == 0.
    shuffled = permuted_scores(cdf, y, np.random.default_rng(42))
    np.testing.assert_allclose(np.unique(shuffled), [0, direct[1]], atol=1e-10)
    assert median_error(forecast, y)[0] == 0.
