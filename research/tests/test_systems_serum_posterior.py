"""Synthetic tests for the serum response distribution. No acquisition imports."""
import numpy as np
import pytest

from vhcell import systems_serum_posterior as model


def test_mixed_median_against_direct_inversion():
    rng = np.random.default_rng(755)
    p = rng.random(70)
    # Sorting must repair crossed estimates and interpolation clamps at both tails.
    z = rng.normal(size=(len(p), 5)) + rng.normal(size=(len(p), 1))
    found = model.mixed_median(p, z)
    for i, row in enumerate(np.sort(z, axis=1)):
        lo, hi = min(row[0], 0.), max(row[-1], 0.)
        for _ in range(60):
            mid = (lo + hi)/2
            cdf = np.interp(mid, row, [.1, .3, .5, .7, .9], left=0., right=1.)
            if p[i]*(mid >= 0) + (1.-p[i])*cdf >= .5:
                hi = mid
            else:
                lo = mid
        assert abs(found[i]-hi) < 1e-12


def test_median_floor_extremes_and_invalid_inputs():
    z = np.tile([5., 3., 1., 2., 4.], (4, 1))
    np.testing.assert_allclose(model.mixed_median(np.array([0., .2, .5, 1.]), z), [3., 2.375, 0., 0.])
    np.testing.assert_allclose(model.mixed_median(np.array([0., .2, .5, 1.]), -z), [-3., -2.375, 0., 0.])
    for p in (np.array([np.nan]), np.array([-1.]), np.array([1.1]), np.zeros(2)):
        with pytest.raises(ValueError):
            model.mixed_median(p, z[:1])


def samples(r=2):
    rng = np.random.default_rng(755)
    g = np.repeat(np.arange(3), 36)
    x = rng.normal(size=(len(g), r, 6))
    x[:, :, 2] = x[:, :, 0]-x[:, :, 1]
    y = rng.normal(size=(len(g), r))
    y[::3] = 0.
    blocks = {k:rng.normal(size=(len(g)+7, 3)) for k in
              ('source','architecture','estradiol','degree','embedding')}
    return g, x, y, blocks


def test_recovery_targets_and_cross_fitting():
    g, x, _, blocks = samples(4)
    other = model.recovery_targets(x)
    for r in range(4):
        omit = np.delete(x, r, axis=1)
        gap = omit[:, :, 2]
        level = omit[:, :, :2].mean(2)
        np.testing.assert_allclose(other[:, r, 0], gap.mean(1))
        np.testing.assert_allclose(other[:, r, 1], level.mean(1))
        np.testing.assert_allclose(other[:, r, 2], abs(gap-x[:, r, 2:3]).mean(1))
        np.testing.assert_allclose(other[:, r, 3], abs(level-x[:, r, :2].mean(1,keepdims=True)).mean(1))
    inputs = model.design(x, np.arange(len(g)), blocks, 'posterior')
    a, _ = model.recovery(inputs, other, g)
    other[g == 0] += 800.
    b, _ = model.recovery(inputs, other, g)
    np.testing.assert_array_equal(a[g == 0], b[g == 0])
    assert np.any(a[g != 0] != b[g != 0])


@pytest.mark.parametrize('mode,omitted', [
    ('no_programs', ('degree', 'embedding')),
    ('degree_only', ('embedding',)),
    ('no_transcript', ('architecture',)),
    ('assay_alone', ('source', 'architecture', 'estradiol', 'degree', 'embedding')),
])
def test_omissions(mode, omitted):
    g, x, y, blocks = samples()
    a = model.design(x, np.arange(len(g)), blocks, mode)
    for name in omitted:
        blocks[name][:] = np.nan
    b = model.design(x, np.arange(len(g)), blocks, mode)
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(b).all()


def test_reference_free_view_and_single_query():
    g, x, y, blocks = samples()
    train = np.arange(len(g))
    test = np.arange(len(g), len(g)+7)
    for mode in ('no_reference', 'posterior'):
        predict = model.fit(train, g, x, y, blocks, mode)
        a = predict(test, x[:7, 0], 0)
        assert np.isfinite(a).all() and a.shape == (7, len(model.EXPERTS))
        changed = x[:7, 0].copy()
        changed[0] += 1e4
        b = predict(test, changed, 0)
        np.testing.assert_array_equal(a[1:], b[1:])
        if mode == 'no_reference':
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(model.design(x, train, blocks, mode),
                                          model.design(x*50, train, blocks, mode))
        with pytest.raises(ValueError):
            predict(train[:7], changed, 0)
        with pytest.raises(ValueError):
            predict(test, x[:7], 0)


def test_all_undetected():
    g, x, y, blocks = samples()
    pred = model.fit(np.arange(len(g)), g, x, y*0, blocks, 'posterior')
    np.testing.assert_array_equal(pred(np.array([len(g)]), x[:1, 0], 1), 0.)
