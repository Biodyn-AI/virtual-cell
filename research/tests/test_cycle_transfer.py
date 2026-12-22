from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cycle_transfer import onset, elapsed_at, duration_risk, phase_reference


def test_crossing_requires_a_confirming_observed_run_and_ignores_birth_peak():
    signal = np.full(65, 0.4)
    signal[:6] = 1.1
    signal[17:20] = 0.9
    signal[20] = np.nan
    signal[21:] = 0.85
    assert onset(signal[:24], 5, 0.7) is None
    assert onset(signal, 5, 0.7) == pytest.approx((4.2, 4.8))
    assert elapsed_at(onset(signal, 5, 0.7), 4.6) is None
    assert elapsed_at(onset(signal, 5, 0.7), 6) == pytest.approx(1.8)


def test_conditional_duration_never_counts_a_cell_already_divided():
    assert duration_risk([4, 5, 9, 11], 5, 4) == pytest.approx(0.5)
    assert duration_risk([3, 4], 5, 4) == pytest.approx(0.5)


def test_cross_section_uses_remaining_time_and_respects_observed_phase_age():
    reference = np.array([[2, 11], [2, 8], [12, 0.5], [12, 1]])
    assert phase_reference(reference, 12, 2) > 0.8
    assert phase_reference(reference, 2, 2) < 0.2
