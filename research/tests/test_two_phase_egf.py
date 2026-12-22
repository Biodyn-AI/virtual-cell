from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_two_phase_egf import late_kernel, late_gain


def test_late_program_is_silent_before_onset_and_renews_stock_afterward():
    t = np.arange(0, 501, 1)
    k = late_kernel(t, np.ones(len(t)), 60, 120)
    assert np.all(k[t <= 120] == 0)
    assert 0 < k[180] < k[480] < 1


def test_late_synthesis_gain_fits_on_top_of_surviving_early_rna():
    early = np.array([1.2, 1.1])
    kernel = np.array([.4, .8])
    observed = np.repeat(np.log2(early + 2 * kernel)[:,None], 3, axis=1)
    assert late_gain(early, kernel, observed) == pytest.approx(2)
