from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_reliability_equals_one_for_repeated_signal_and_zero_for_opposing_measurements():
    from competitive_wtc_states30 import components

    first = np.array([[-1.0, -1.0], [1.0, 1.0]])
    second = first.copy()
    second[:, 1] *= -1
    common, specific, weights = components(np.stack([first, second]), bins=2)
    np.testing.assert_allclose(common, 0)
    np.testing.assert_allclose(specific[:, 0], first[:, 0])
    np.testing.assert_allclose(weights, [1.0, 0.0])
    with pytest.raises(ValueError):
        components(np.array([first]))


def test_detection_thinning_predicts_one_or_more_molecules_exactly():
    from competitive_wtc_states30 import detection_grid

    counts = np.array([0, 1, 2, 2])
    np.testing.assert_allclose(detection_grid(counts, [0, 0.5, 1]), [0, 0.5, 0.75])
    with pytest.raises(ValueError):
        detection_grid([0, -1], [0.1])


def test_calibration_uses_only_sources_and_chooses_simplest_tied_forecast():
    from competitive_wtc_states30 import fit

    signal = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 2.0]])
    estimates, settings = fit(np.stack([signal] * 4))
    np.testing.assert_allclose(estimates['reliability'], signal)
    assert settings['reliability']['mean_gain'] == 1
    zeros, ties = fit(np.zeros((4, 3, 2)))
    assert ties['calibrated_direct']['specific_gain'] == 0
    np.testing.assert_array_equal(zeros['reliability'], 0)


def test_scoring_reorders_both_axes_and_pairs_errors_against_named_model(tmp_path):
    from competitive_crispri import load
    from competitive_median import file_hash
    from competitive_wtc_states30 import score_bank

    predictions = tmp_path / 'forecasts.npz'
    observations = tmp_path / 'observed.npz'
    scores = tmp_path / 'scores.json.gz'
    y = np.array([[0., 2., 4.], [1., 2., -1.], [3., 0., 1.]])
    np.savez(predictions, targets=['A', 'B', 'C'], genes=['X', 'Y', 'Z'],
             unchanged=np.zeros_like(y), kolf=y)
    truth = y[[1, 0, 2]][:, [2, 0]]
    np.savez(observations, targets=['B', 'A', 'C'], genes=['Z', 'X'], h1_depth=truth, wtc_depth=truth)
    with pytest.raises(ValueError, match='seal'):
        score_bank(predictions, 'wrong', observations, scores, 'kolf')
    score_bank(predictions, file_hash(predictions), observations, scores, 'kolf')
    r = load(scores)
    assert r['genes'] == 2 and r['candidate'] == 'kolf'
    assert r['targets'] == ['B', 'A', 'C']
    assert r['reports']['h1_depth']['kolf']['mae'] == 0
    delta = r['reports']['h1_depth']['unchanged']
    assert delta['mae_gain'] == pytest.approx(np.abs(truth).mean())
    assert delta['wins'] == 3 and delta['mae_interval'][0] > 0


def test_hybrid_seals_common_axes_then_adds_once(tmp_path):
    from competitive_crispri import dump, load
    from competitive_median import file_hash
    from competitive_wtc_states30 import combine

    src, sample = tmp_path / 'source.npz', tmp_path / 'sample.npz'
    seal = tmp_path / 'source.json.gz'
    y = np.arange(6).reshape(2, 3) / 10
    np.savez(src, targets=['A', 'B'], genes=['P', 'Q', 'R'], unchanged=0*y,
             reliability=y, direct=2*y)
    np.savez(sample, targets=['B', 'A'], genes=['R', 'P'], bootstrap=np.array([[3, 4], [1, 2]]))
    dump(seal, {'sha256':file_hash(src)})
    combine(src, seal, sample, 'bootstrap', tmp_path/'merged.npz')
    with np.load(tmp_path/'merged.npz') as f:
        assert f['targets'].tolist() == ['B', 'A']
        assert f['genes'].tolist() == ['P', 'R']
        np.testing.assert_allclose(f['hybrid'], [[4.3, 3.5], [2., 1.2]])
        np.testing.assert_array_equal(f['sampling'], [[4, 3], [2, 1]])
    assert load(tmp_path/'merged.json.gz')['sampling'] == file_hash(sample)
