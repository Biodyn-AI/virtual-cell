import numpy as np
from scripts import division1132 as model


def test_forward_exclusion_and_time_origin():
    x = np.zeros((14, 30))
    x[:, 0] = np.arange(33.5, 40.5, .5)
    # A query label could be known early for a split, but include only completed horizons.
    lag = np.arange(14)
    before = model.cutoff(x, lag, 36)
    lag[2:] = 0
    after = model.cutoff(x, lag, 36)
    assert np.array_equal(before[0], after[0])
    assert np.array_equal(before[1], after[1])
    assert before[0][:, 0].tolist() == [33.5, 34]
    assert before[1].tolist() == [0, 1]


def test_half_hour_lags_and_interruptions():
    np.testing.assert_array_equal(model.classes(np.array([-1, 0, 1, 2, 3, 5, 6, 8]), 2),
                                  [0, 0, 1, 1, 2, 3, 3, 4])


def test_fusion_shrinks_tiny_samples_and_weights_recordings():
    pred = np.array([[.91, .21], [.80, .1], [.75, .02]])
    y = np.array([1., 1., 0.])
    recordings = np.array([0, 0, 1])
    w = model.fusion(pred, y, recordings)
    assert np.all(w >= 0)
    np.testing.assert_allclose(w.sum(), 1)
    assert np.max(abs(w-.5)) < .1
    # Inverse sizes prevent a big field dominating the point estimate.
    assert model.losses(recordings, y, pred).shape == (2, 2)
    np.testing.assert_allclose(model.losses(recordings, y, pred)[1], pred[2]**2)


def test_late_individual_tracks_cannot_shift_a_previous_prediction():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(90, 30))
    x[:, 0] = np.arange(len(x))/2 + 2
    x[:, 1] = abs(x[:, 1])
    x[:, 23:28] = abs(x[:, 23:28])
    base = model.features(x, 'Granada')
    x[-10:] = 100
    np.testing.assert_allclose(model.features(x, 'Granada')[:-10], base[:-10])
