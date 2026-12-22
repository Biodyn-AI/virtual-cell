import numpy as np
from scripts import live1131 as live


def nuclei(x):
    # A translated, nonintersecting synthetic field.
    y, u = np.mgrid[:192, :240]
    pixels = np.full(y.shape, 70.)
    for j in range(3):
        for i in range(4):
            pixels[((u-36-51*i-x)**2 + (y-42-50*j)**2) < 14**2] = 900
    return live.segment(pixels, 30)


def test_online_links_and_eligibility():
    frames = [nuclei(i) for i in range(6)]
    assert all(len(f) == 12 for f in frames)
    rows = live.examples(frames)
    np.testing.assert_array_equal(rows['clock'], np.repeat([3, 4], 12))
    np.testing.assert_allclose(rows['target'][:, :3], np.tile([0., 0., 1/30], (24, 1)), atol=.004)
    np.testing.assert_equal(rows['target'][:, 3], 1)
    # Loss to follow-up must not change who got a forecast or its predictors.
    changed = live.examples(frames[:4] + [frames[4][1:], frames[5]])
    for key in ('x', 'direction', 'clock', 'index'):
        np.testing.assert_allclose(rows[key][:12], changed[key][:12])
    assert changed['target'][0, 3] == 0
    assert np.isnan(changed['target'][0, :3]).all()
    assert len(changed['clock']) == 23


def test_nearest_matching_is_unique_and_has_range_limit():
    a = nuclei(0)
    b = a[[0, 0, 2]].copy()
    b[1, 0] += .2
    b[2, 1] += 90
    ids = live.match(a, b)
    assert ids[0] == 0
    assert (ids[1:] == -1).all()
    assert (live.match(a, b[:0]) == -1).all()


def test_no_features_or_labels_from_a_missing_future():
    a = nuclei(0)
    rows = live.examples([a]*4 + [a[:0]] + [a]*5)
    np.testing.assert_array_equal(rows['clock'], np.repeat([3, 8], 12))
    assert np.isfinite(rows['x']).all()
    assert np.isfinite(rows['direction']).all()
