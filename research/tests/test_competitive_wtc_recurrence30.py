from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_six_disjoint_pairs_and_calibration_uses_other_states_only():
    from competitive_wtc_recurrence30 import splits, calibration

    assert len(splits()) == 6
    for earlier, later in splits():
        assert set(earlier).isdisjoint(later) and set(earlier + later) == set(range(4))
    rng = np.random.default_rng(41)
    example = rng.normal(size=(4, 11))
    donors = np.repeat(example[None, ...], 4, axis=0)
    fixed = calibration({'held': np.full_like(donors, np.nan), 'one': donors, 'two': donors}, 'held')
    assert fixed['trained_states'] == ['one', 'two']
    assert fixed['mean_gain'] == 1 and fixed['specific_gain'] == 1


def test_mismatched_errors_and_correlation_use_all_nonidentical_pairs():
    from competitive_wtc_recurrence30 import association, mismatch_error

    y = np.array([[1.0, 0.0, 3.0], [-2.0, 1.0, 0.0], [0.0, -2.0, 1.0]])
    x = y + np.array([[2.0], [0.0], [-1.0]])
    diagonal, off, gap, leave = association(y, x)
    rho = np.corrcoef(y, x)[:3, 3:]
    assert diagonal == pytest.approx(1)
    assert off == pytest.approx(rho[~np.eye(3, dtype=bool)].mean())
    assert gap == pytest.approx(diagonal - off)
    assert len(leave) == len(y)
    brute = [
        np.mean([np.abs(row - pred).mean() for j, pred in enumerate(x) if i != j])
        for i, row in enumerate(y)
    ]
    np.testing.assert_allclose(mismatch_error(y, x), brute)


def test_prior_mean_and_target_residual_are_separately_calibrated():
    from competitive_wtc_recurrence30 import predict

    first = np.array([[1.0, 4.0], [3.0, 6.0], [5.0, 2.0]])
    prior = np.stack((first, first + 2))
    np.testing.assert_allclose(predict(prior, 1, 1), first + 1)
    np.testing.assert_allclose(predict(prior, 0.5, 0), np.tile((first + 1).mean(0) * 0.5, (3, 1)))
    with pytest.raises(ValueError):
        predict(prior[:1], 1, 1)


def test_portable_forecaster_reorders_genes_and_targets_and_requires_distinct_input_libraries(tmp_path):
    from competitive_wtc_recurrence30 import forecast

    model = tmp_path / 'model.npz'
    np.savez(
        model,
        states=['stem', 'cm', 'npc'],
        genes=['G1', 'G2'],
        targets=['A', 'B'],
        constant_gains=np.array([[0.5, 1.0], [1.0, 1.0], [0.25, 0.5]]),
        agreement_gains=np.ones((3, 2)),
    )
    early = tmp_path / 'early.npz'
    output = tmp_path / 'forecast.npz'
    inputs = dict(
        targets=['B', 'A'],
        genes=['G2', 'G1'],
        libraries=np.array([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 3.0], [4.0, 5.0]]]),
    )
    np.savez(early, library_ids=['first', 'second'], **inputs)
    forecast(model, 'cm', early, output)
    with np.load(output) as actual:
        assert actual['genes'].tolist() == ['G1', 'G2'] and actual['targets'].tolist() == ['A', 'B']
        np.testing.assert_allclose(actual['prediction'], [[4.5, 3.5], [2.5, 1.5]])
    np.savez(early, library_ids=['first', 'first'], **inputs)
    with pytest.raises(ValueError, match='distinct'):
        forecast(model, 'cm', early, output)
