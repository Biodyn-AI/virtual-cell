import numpy as np
import pytest
from scripts.repeat_five_offset import METHODS, predict, shrink, project, adjust
from scripts.repeat_five_cdf import base_cdf
from scripts.repeat_five_forest import partitions, reference_forest
from scripts.repeat_five_pooling import PRIOR
from scripts.repeat_surface_score import GRID, WIDTHS


def panels():
    rng = np.random.default_rng(527)
    x = rng.poisson(1.7, (4, 128, 5))
    y = rng.poisson(3.2, (4, 128, 6))
    q = rng.poisson(2.1, (15, 5))
    return x, y, q


def test_forecast_uses_only_other_participants():
    x, y, q = panels()
    b, r, flat, raw, gap = predict(x, y, q, 1, trees=3)
    assert gap < 1e-14
    keep = [0, 2, 3]
    xx = x[keep].reshape(-1, 5)
    yy = y[keep].reshape(-1, 6)
    splits = partitions(np.log1p(xx), yy, np.log1p(np.vstack((x[1], q))), True, 3)
    cdf = reference_forest(yy, splits)
    observed = y[1, :, :, None] <= GRID[:-1]
    np.testing.assert_allclose(b, cdf[128:].mean(0))
    np.testing.assert_allclose(r, observed - cdf[:128])
    np.testing.assert_allclose(flat, (yy[:, :, None] <= GRID[:-1]).mean(0))
    np.testing.assert_allclose(raw, observed - flat)
    y[1] += 200
    after = predict(x, y, q, 1, trees=3)
    np.testing.assert_array_equal(b, after[0])
    np.testing.assert_array_equal(flat, after[2])
    np.testing.assert_allclose(r - after[1], observed.astype(float) - (y[1, :, :, None] <= GRID[:-1]))


def test_small_group_and_invalid_inputs():
    x, y, q = panels()
    for a, b, c in [(x[:1], y[:1], q), (x, y[:-1], q), (x, y, q[:, :4]),
                    (x[:, :127], y[:, :127], q), (x, y, q[:0]), (-x, y, q)]:
        with pytest.raises(ValueError):
            predict(a, b, c, 0, trees=1)


def test_multiplier_matches_literal_distinct_pairs():
    rng = np.random.default_rng(2)
    r = rng.uniform(-.3, .3, (3, 128, 6, 64)) + .02
    m, s, common, threshold, gap = shrink(r)
    assert gap < 1e-12
    np.testing.assert_allclose(m, r.mean(1))
    # Literal pair enumeration on selected columns, independently of sample variance.
    for j, k in [(0, 0), (3, 24), (5, 63)]:
        values = r[:, :, j, k]
        pairs = values[:, :, None] * values[:, None, :]
        cross = pairs[:, ~np.eye(128, dtype=bool)].mean(1)
        ratio = np.clip(cross.sum() / (m[:, j, k]**2).sum(), 0, 1)
        assert abs(ratio - threshold[j, k]) < 1e-12
    second = (m**2).sum(0)
    signal = second - r.var(1, ddof=1).sum(0)/128
    np.testing.assert_allclose(s, np.clip((signal @ WIDTHS)/(second @ WIDTHS), 0, 1))
    assert abs(common - (signal @ WIDTHS).sum()/(second @ WIDTHS).sum()) < 1e-12


def test_zero_noise_and_pure_noise():
    r = np.zeros((2, 128, 6, 64))
    r[:, :, 0] = .25
    r[:, ::2, 1] = .25
    r[:, 1::2, 1] = -.25
    m, s, shared, t, gap = shrink(r)
    np.testing.assert_allclose(s, [1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(t, np.broadcast_to(s[:, None], (6, 64)))
    assert shared < 1 and gap < 1e-12


def test_weighted_projection_clips_after_pooling():
    row = np.r_[-.2, .95, .15, np.ones(60), 1.4]
    expected = row.clip(0, 1)
    expected[1:3] = np.average(row[1:3], weights=WIDTHS[1:3])
    actual, gap = project(row[None, None, :])
    np.testing.assert_allclose(actual[0, 0], (128*expected + .25*PRIOR)/128.25)
    assert gap < 1e-12


def test_controls_alignment_rotation_and_marginal_recovery():
    x, y, q = panels()
    values = [predict(x, y, q, i, trees=2) for i in range(len(x))]
    base, r, flat, raw = [np.stack(v) for v in list(zip(*values))[:4]]
    limits, info = adjust(base, r, flat, raw)
    assert limits.shape == (4, 8, 6, 64) and METHODS[-1] == 'offset_joint'
    assert np.diff(limits, axis=-1).min() >= 0. and 0 <= limits.min() <= limits.max() <= 1.
    s = np.array(info['multiplier'])
    rotated = base + np.roll(r.mean(1), 1, axis=0)*s[:, None]
    np.testing.assert_allclose(limits[:, METHODS.index('offset_rotated')], project(rotated)[0])
    np.testing.assert_allclose(limits[:, METHODS.index('offset_peer')], project(base)[0])
    np.testing.assert_allclose(limits[:, -1], project(base+r.mean(1)*s[:, None])[0])
    # With a constant peer forecast the full personal shift recovers the empirical CDF.
    uniform = adjust(flat, raw, flat, raw)[0]
    np.testing.assert_allclose(uniform[:, 1], np.stack([base_cdf(v) for v in y]), atol=1e-14)
