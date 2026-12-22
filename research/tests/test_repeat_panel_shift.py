"""Verify descriptive panel contrasts without any archived participants."""
import numpy as np
import pytest

from scripts.repeat_panel_shift import exposure, subset, verify_replay
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_surface_score import GRID


def test_reference_rates_and_subject_correlations_are_separate():
    x = np.zeros((2, 4, len(INPUTS)), int)
    y = np.zeros((2, 4, len(TARGETS)), int)
    x[:, :, INPUTS.index('CD45RO')] = [1, 2, 1, 2]
    x[1, 2:, INPUTS.index('CD27')] = [1, 2]
    y[0, :, TARGETS.index('CD45RA')] = [2, 3, 2, 3]
    y[1, :, TARGETS.index('CD45RA')] = [10, 4, 10, 4]
    summary = exposure(x, y, 2)
    assert summary['reference_zeros'] == 24
    assert summary['reference_cd27_ge2'] == 0
    assert summary['median_detected'] == 1
    assert summary['cd27_zero_fraction'] == .75
    assert summary['mean_cd45ro_ra_correlation'] == pytest.approx(0, abs=1.e-12)


def test_subset_includes_two_and_scores_only_its_rows():
    x = np.zeros((4, len(INPUTS)), int)
    x[:, INPUTS.index('CD27')] = [0, 1, 2, 3]
    y = np.array([[4], [4], [0], [1]])
    measured = (y[..., None] <= GRID[:-1]).astype(float)
    rival = np.ones_like(measured)
    model = measured.copy()
    model[:2] = 0
    count, gain_sum, log_sums = subset(x, y, model, rival)
    assert count == 2
    assert gain_sum == pytest.approx(np.log(2))
    np.testing.assert_allclose(log_sums[:, 0], [np.log(2), np.log(2), 0])
    assert subset(x[:2], y[:2], model[:2], rival[:2])[0] == 0


def test_verification_rejects_another_digest_before_reading_banks(tmp_path, monkeypatch):
    monkeypatch.setattr('scripts.repeat_panel_shift.verify_stage', lambda root, stage: {'release': 'bad'})
    with pytest.raises(ValueError, match='scored'):
        verify_replay(tmp_path)
