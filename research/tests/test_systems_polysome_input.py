"""Synthetic tests of the measurement boundary, correction and paired scoring."""
import numpy as np
import pytest

from scripts import systems_polysome_input as study


def panel(r=3):
    return np.random.default_rng(23).poisson(25, size=(128, 2, 2, r)).astype(float)


@pytest.mark.parametrize('r', [2, 3, 4])
@pytest.mark.parametrize('q', [.1, 1.])
def test_query_excludes_all_exposed_polysomes_and_nonquery_columns(r, q):
    raw = panel(r)
    groups = np.arange(len(raw)) % 4
    for k in range(r):
        packet = study.packet(raw, k)
        assert not np.shares_memory(raw, packet)
        altered = raw.copy()
        altered[:, 1, 1] = 100000
        altered[:, :, :, np.arange(r) != k] = 99
        np.testing.assert_array_equal(packet, study.packet(altered, k))
        x = study.assay(packet, groups, q)
        # Changes on our chromosome cannot affect another held gene's scales.
        altered[0, 0] = 50
        altered[0, 1, 0] = 5000
        newer = study.assay(study.packet(altered, k), groups, q)
        np.testing.assert_array_equal(x[4::4], newer[4::4])
        training = packet[groups != 0]
        expected = np.log2(1 + packet[0] / (q * np.median(training, axis=0)))
        np.testing.assert_allclose(x[0, :3], expected)
        assert x[0, 3] == pytest.approx(expected[2] - expected[0])


@pytest.mark.parametrize('r', [2, 3, 4])
def test_labels_are_complementary_in_both_fractions(r):
    raw = panel(r)
    groups = np.arange(len(raw)) % 4
    target, reference = study.outcomes(raw, groups, .1)
    assert target.shape == reference.shape == (128, r, 2)
    for k in range(r):
        modified = raw.copy()
        modified[0, :, :, k] += 500
        different, _ = study.outcomes(modified, groups, .1)
        np.testing.assert_array_equal(different[:, k], target[:, k])
        train_median = np.median(raw[groups != 0], axis=0)
        levels = np.log2(1 + raw[0] / (.1 * train_median))
        delta = levels[1] - levels[0]
        expected = delta[:, np.arange(r) != k].mean(1)
        np.testing.assert_allclose(target[0, k], [expected[1], expected[1] - expected[0]])
        np.testing.assert_allclose(reference[0, k], [delta[1, k], delta[1, k] - delta[0, k]])


def test_shrinkage_with_unmeasured_genes_and_invalid_inputs():
    raw = panel()
    raw[:10] = 0
    groups = np.arange(len(raw)) % 4
    x = study.assay(study.packet(raw, 0), groups, 1.)
    assert np.isfinite(x).all()
    assert np.all(x[:, -2] >= .02)
    assert np.allclose(x[:, -1], x[:, 3]**3 / (x[:, 3]**2 + x[:, -2]**2))
    with pytest.raises(ValueError):
        study.packet(raw, -1)
    with pytest.raises(ValueError):
        study.assay(np.zeros((128, 3)), groups, .1)
    with pytest.raises(ValueError):
        study.assay(np.zeros((128, 4)), groups, .1)


def test_mixtures_and_rival_selection():
    initial = np.array([[0., 4., 1.], [3., 1., 1.]])
    labels, expanded, outside = study.mixtures(['zero', 'input', study.NOMINEE], initial)
    assert expanded.shape == (2, 12) and len(labels) == len(set(labels)) == 12
    np.testing.assert_equal(expanded[:, labels.index('25%:zero+input')], [3., 1.5])
    assert [labels[i] for i in np.flatnonzero(outside)] == [
        'zero', 'input', '25%:zero+input', '50%:zero+input', '75%:zero+input']
    # Best rival switches when resampling the two chromosomes.
    losses = np.array([[1., 5., 2.], [6., 1., 2.]])
    np.testing.assert_allclose(study.gains(losses, 2, [0, 1]), [-100., -100.])
    np.testing.assert_allclose(study.gains(losses.mean(0)[None, :], 2, [0, 1]), [100/3])


def test_scalar_loss_matches_grouped_paired_estimate():
    rng = np.random.default_rng(1)
    raw = panel(2)
    groups = np.arange(len(raw)) % 4
    target, ref = study.outcomes(raw, groups, .1)
    guesses = rng.normal(size=(len(raw), 2, 4))
    labs = ['zero', 'input', study.NOMINEE, 'without_atlas']
    scores = study.assess(labs, guesses, target[:, :, 0], ref[:, :, 0], groups)
    _, forecasts, _ = study.mixtures(labs, guesses)
    actual = np.abs(forecasts - target[:, :, 0, None]).mean((0, 1))
    np.testing.assert_allclose(list(scores['mae'].values())[:-1], actual)
    gain = 100 * (1 - actual[2] / np.delete(actual, 2).min())
    assert scores['comparisons']['all']['gain'] == pytest.approx(gain)
    assert len(scores['comparisons']['all']['omissions']) == 4


def test_forecast_synthetic_run_and_matched_offsets():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(500, 18))
    y = rng.normal(size=500)
    w = np.ones(500)
    first = study.forecast(features, y, w, features[:15])
    second = study.forecast(features, y, w, features[:15])
    assert first.shape == (15, len(study.LABELS)) and np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:, 0], np.zeros(15))
    np.testing.assert_array_equal(first[:, 1], features[:15, 3])
    np.testing.assert_array_equal(first[:, 3], features[:15, 9])
    changed = features.copy()
    changed[:, 10:] = 0
    removed = study.forecast(changed, y, w, changed[:15])
    np.testing.assert_array_equal(first[:, -2], removed[:, -2])
    np.testing.assert_array_equal(removed[:, -1], removed[:, -2])


def test_repeated_axes_and_fits_use_only_visible_measurements():
    raw = panel(3)
    groups = np.arange(len(raw)) % 4
    bio = np.arange(len(raw) * 8).reshape(len(raw), 8)
    x = study.predictors([study.packet(raw, k) for k in range(3)], groups, .1, bio)
    assert x.shape == (128, 3, 18)
    raw[:, 1, 1] = -1
    modified = study.predictors([study.packet(raw, k) for k in range(3)], groups, .1, bio)
    np.testing.assert_array_equal(modified, x)
    np.testing.assert_array_equal(x[:, 1, 10:], bio)
    with pytest.raises(ValueError):
        study.outcomes(raw, groups, .1)
