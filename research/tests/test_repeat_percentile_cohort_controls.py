import numpy as np
import pytest
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from scripts.repeat_percentile_cohort_controls import features, predict


def samples():
    rng = np.random.default_rng(42)
    x = [rng.integers(0, 20, (128, 6), dtype=np.uint16) for _ in range(3)]
    y = [rng.integers(0, 30, (128, 6)) for _ in range(3)]
    query = [rng.integers(0, 20, (n, 6)) for n in (9, 6, 8)]
    for i in range(3):
        x[i][:, 0] = 4
        query[i][:, 0] = 4
        y[i][:, 2] = 0
    return x, y, query


def test_features_use_reference_log_scale_and_joint_tie_midpoints():
    x, _, query = samples()
    current = features(x[0], query[0])
    assert current.shape == (137, 18)
    combined = np.vstack((x[0], query[0]))
    log = np.log1p(combined.astype(float))
    expected = (log-log[:128].mean(0))/np.maximum(.15, log[:128].std(0))
    np.testing.assert_allclose(current[:, :6], expected, atol=1.e-12)
    np.testing.assert_allclose(current[:, 12:], log/2, atol=1.e-12)
    for i in (0, 79, 133):
        left = (combined < combined[i]).mean(0)
        right = (combined <= combined[i]).mean(0)
        np.testing.assert_allclose(current[i, 6:12], (left+right-1)*np.sqrt(3), atol=1.e-12)


def kernel_refit(train, target, test):
    # Literal refit with a free intercept, independent of the block-deletion identity.
    def kernel(a, b):
        return np.exp(-np.square(a[:, None]-b).sum(2)/24)

    n = len(train)
    system = np.ones((n+1, n+1))
    system[:n, :n] = kernel(train, train)+np.eye(n)
    system[-1, -1] = 0.
    coef = np.linalg.solve(system, np.vstack((target, np.zeros(6))))
    return kernel(test, train) @ coef[:-1] + coef[-1]


def test_group_deletion_matches_literal_kernel_refits_and_ridge():
    x, y, query = samples()
    estimates = predict(x, y, query)
    assert list(estimates) == ['cohort_extra_2', 'cohort_extra_8', 'cohort_forest_2',
                               'cohort_forest_8', 'cohort_ridge', 'cohort_kernel',
                               'cohort_kernel_others', 'cohort_kernel_local',
                               'cohort_boost_3', 'cohort_boost_6']
    for predictions in estimates.values():
        assert len(predictions) == len(query)
        for p, q in zip(predictions, query):
            assert p.shape == q.shape and p.dtype.kind == 'f' and 0 <= p.min() <= p.max() <= 1
            np.testing.assert_allclose(p[:, 2], .5, atol=1.e-12)
    blocks = [features(a, b) for a, b in zip(x, query)]
    train = np.vstack([v[:128] for v in blocks])
    target = np.vstack([(rankdata(t, axis=0)-.5)/128 for t in y])
    owner = np.repeat(np.arange(len(x)), 128)
    for i, block in enumerate(blocks):
        test = block[128:]
        expected = {'cohort_ridge': Ridge(alpha=16).fit(train, target).predict(test)}
        for suffix, keep in [('', owner >= 0), ('_others', owner != i), ('_local', owner == i)]:
            expected['cohort_kernel'+suffix] = kernel_refit(train[keep], target[keep], test)
        for key, raw in expected.items():
            np.testing.assert_allclose(estimates[key][i], np.clip(raw-raw.mean(0)+.5, 0., 1.),
                                       rtol=0., atol=1.e-11)


def test_forecasts_follow_participant_and_query_order_and_use_only_allowed_targets():
    x, y, query = samples()
    first = predict(x, y, query)
    order = [1, 2, 0]
    reordered = predict([x[i] for i in order], [y[i] for i in order],
                        [query[i][::-1] for i in order])
    for key in first:
        for j, i in enumerate(order):
            np.testing.assert_allclose(reordered[key][j], first[key][i][::-1], atol=1.e-11, rtol=0.)
    changed = predict(x, [y[0][::-1], *y[1:]], query)
    np.testing.assert_allclose(first['cohort_kernel_others'][0], changed['cohort_kernel_others'][0],
                               atol=1.e-11, rtol=0.)
    assert not np.allclose(first['cohort_kernel_local'][0], changed['cohort_kernel_local'][0])
    for i in (1, 2):
        np.testing.assert_array_equal(first['cohort_kernel_local'][i], changed['cohort_kernel_local'][i])


def test_counts_and_reference_sizes_are_checked_before_fitting():
    x, y, query = samples()
    with pytest.raises(ValueError):
        predict(x[:1], y[:1], query[:1])
    with pytest.raises(ValueError):
        predict(x, y, query[:2])
    with pytest.raises(ValueError):
        features(x[0][1:], query[0])
    with pytest.raises(ValueError):
        features(x[0], query[0].astype(float))
    with pytest.raises(ValueError):
        predict(x, [y[0], y[1], -y[2]], query)
