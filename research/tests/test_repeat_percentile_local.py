"""Synthetic 16-reference comparisons independent of the pooled model."""
import numpy as np
import pytest

from scripts.repeat_percentile_local import predict


def sample(n=29):
    rng = np.random.default_rng(1284)
    x = rng.poisson([0, 1, 3, 5, 2, 8], (16, 6))
    y = rng.integers(0, 4, (16, 6))
    query = rng.poisson([0, 2, 4, 6, 8, 2], (n, 6))
    pooled = rng.random((16+n, 6))
    return x, y, query, pooled


def center(values):
    return np.clip(.5 + values - values.mean(0), 0., 1.)


def naive(x, y, query, pooled):
    ranks = np.stack([((y < row) + .5*(y == row)).mean(0) for row in y])
    log = np.log1p(np.vstack([x, query]).astype(float))
    log /= np.maximum(log.std(axis=0), .15)
    # Explicit unpenalized intercepts instead of centering features and targets.
    linear = np.column_stack([np.ones(len(log)), log])
    augmented = np.vstack([linear[:16], np.column_stack([np.zeros(6), 4*np.eye(6)])])
    distances = np.array([[np.linalg.norm(a-b) for b in log[:16]] for a in log])
    kernel = np.exp(-distances**2/12.)
    system = np.block([[kernel[:16] + np.eye(16), np.ones((16, 1))],
                       [np.ones((1, 16)), np.zeros((1, 1))]])

    def fit(target):
        coeff = np.linalg.lstsq(augmented, np.vstack([target, np.zeros((6, 6))]), rcond=None)[0]
        dual = np.linalg.solve(system, np.vstack([target, np.zeros((1, 6))]))
        return linear[16:] @ coeff, kernel[16:] @ dual[:16] + dual[16]

    ridge, smooth = fit(ranks)
    residual, correction = fit(ranks - pooled[:16])
    closest = []
    for row in distances[16:]:
        cutoff = sorted(row)[3]
        lower = ranks[row < cutoff]
        tied = ranks[row == cutoff]
        closest.append((lower.sum(0) + (4-len(lower))*tied.mean(0))/4)
    scaled = np.empty_like(pooled[16:])
    for j in range(6):
        design = np.column_stack([np.ones(16), pooled[:16, j]])
        design = np.vstack([design, [0., np.sqrt(.5)]])
        target = np.r_[ranks[:, j], np.sqrt(.5)]
        intercept, slope = np.linalg.lstsq(design, target, rcond=None)[0]
        scaled[:, j] = intercept + slope*pooled[16:, j]
    return dict(local_ridge=center(ridge), local_kernel=center(smooth),
                local_nearest=center(np.stack(closest)), local_scale=center(scaled),
                local_linear_update=center(pooled[16:]+residual),
                local_kernel_update=center(pooled[16:]+correction))


@pytest.mark.parametrize("n", [2, 31])
def test_six_methods_match_explicit_intercepts_and_ranks(n):
    x, y, query, pooled = sample(n)
    x[:8] = x[0]  # Force a tie across the four-neighbor boundary.
    query[0] = x[0]
    expected = naive(x, y, query, pooled)
    actual = predict(x, y, query, pooled)
    assert list(actual) == list(expected)
    for name, values in actual.items():
        assert values.shape == (n, 6) and values.dtype == np.float64
        np.testing.assert_allclose(values, expected[name], atol=2e-13, rtol=0.)


def test_tied_boundary_splits_remaining_mass_only():
    x, y, query, pooled = sample(3)
    x[:] = 10
    x[:2] = 0
    x[2:8] = 1
    query[:] = [[0]*6, [1]*6, [10]*6]
    y[:] = np.arange(16)[:, None]
    ranks = (np.arange(16) + .5) / 16
    partial = (ranks[:2].sum() + 2 * ranks[2:8].mean()) / 4
    expected = center(np.array([partial, ranks[2:8].mean(), ranks[8:].mean()]))
    nearest = predict(x, y, query, pooled)["local_nearest"]
    np.testing.assert_allclose(nearest, np.tile(expected[:, None], (1, 6)))


def test_permutations_preserve_visible_and_hidden_roles_and_cell_identity():
    x, y, query, pooled = sample()
    rng = np.random.default_rng(530)
    ref, rows = rng.permutation(16), rng.permutation(len(query))
    visible, hidden = rng.permutation(6), rng.permutation(6)
    before = predict(x, y, query, pooled)
    after = predict(x[ref][:, visible], y[ref][:, hidden], query[rows][:, visible],
                    pooled[np.r_[ref, 16+rows]][:, hidden])
    for name, values in after.items():
        np.testing.assert_allclose(values, before[name][rows][:, hidden], atol=2e-13, rtol=0.)


def test_all_ties_constant_features_and_center_before_clip():
    x = np.zeros((16, 6), dtype=np.uint32)
    query = np.zeros((3, 6), dtype=np.uint16)
    pooled = np.zeros((19, 6), dtype=np.float32)
    pooled[-1] = 1
    field = predict(x, x, query, pooled)
    for name, values in field.items():
        if name in ("local_ridge", "local_kernel", "local_nearest"):
            np.testing.assert_array_equal(values, np.full(query.shape, .5))
        else:
            np.testing.assert_allclose(values, [[1/6]*6, [1/6]*6, [1.]*6])


def test_reject_invalid_reference_query_or_pooled_predictions():
    x, y, query, pooled = sample()
    for k, alternatives in enumerate([
        [x[:15], x[:, :-1], -x, x.astype(float), x.astype(bool)],
        [y[:15], y[:, :-1], -y, y.astype(float)],
        [query[:1], query[:, :-1], query[None], query.astype(float), -query],
        [pooled[1:], pooled[:, :-1], pooled[None], pooled.astype(str), -pooled, pooled + 1,
         np.full_like(pooled, np.nan), np.full_like(pooled, np.inf)],
    ]):
        for bad in alternatives:
            args = [x, y, query, pooled]
            args[k] = bad
            with pytest.raises(ValueError):
                predict(*args)
