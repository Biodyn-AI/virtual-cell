import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_rna_clock import response_kernel, cohort_contrast, calibrated_fold
from fit_palbo_rna_synthesis import serial_fraction


def test_withdrawal_subtracts_delayed_step_without_erasing_accumulated_rna():
    half_life = 8.
    assert response_kernel(24, half_life, 0.) == serial_fraction(24, half_life)
    assert response_kernel(48, half_life, 1.) == serial_fraction(48, half_life)
    assert response_kernel(48, half_life, .5) == pytest.approx(
        serial_fraction(48, half_life) - .5 * serial_fraction(24, half_life))
    assert response_kernel(144, half_life, 0.) < response_kernel(48, half_life, 0.)
    assert calibrated_fold(-1., half_life, 24., 1., 1.) == pytest.approx(-1.)
    assert calibrated_fold(3., half_life, 48., 0., 0.) == 0.


def test_contrast_uses_own_controls_and_excludes_low_reads_for_every_method():
    counts = np.array([[100, 100, 50, 50], [30, 30, 30, 30], [3, 3, 9, 9], [300, 300, 300, 300]])
    folds, _ = cohort_contrast(['affected', 'fixed', 'low', 'reference'], counts, 2, 'median_ratio')
    assert set(folds) == {'affected','fixed','reference'}
    assert folds['fixed'] == pytest.approx(0.)
    assert folds['affected'] == pytest.approx(np.log2(50.5/100.5))
