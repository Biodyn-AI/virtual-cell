import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_rna_model import dilution, select_strength


def test_extra_synthesis_lowers_old_fraction_and_missing_rna_leaves_forecast_intact():
    p = np.array([0.5, 0.5, 0.5, 0.5])
    r = np.array([1.0, -1.0, np.nan, 2.0])
    d = dilution(p, r, 1.0)
    np.testing.assert_allclose(d, [-1 / 6, 1 / 6, 0, -0.3])
    np.testing.assert_array_equal(dilution(p, r, 0), 0)


def test_correction_is_estimated_only_from_cross_fitted_training_rows_and_ties_choose_zero():
    p = np.full(12, 0.6)
    r = np.linspace(-2, 2, 12)
    b = np.zeros(12)
    y = dilution(p, r, 0.4)
    assert np.isclose(select_strength(p, r, b, y), 0.4)
    assert select_strength(p, np.full(12, np.nan), b, y) == 0
