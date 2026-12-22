import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_steady_state_with_constant_kinase_and_exact_complete_switch():
    from rb_phase_total_forecast import total_fold
    t = np.arange(0., 49., .5)
    p = .8
    np.testing.assert_allclose(total_fold(t, np.ones_like(t), p, 12), 1.)
    low = 1 - p * (1 - 6.4 / 37.3)
    np.testing.assert_allclose(total_fold(t, np.zeros_like(t), p, 0),
                               low + (1-low)*np.exp(-math.log(2)*t/6.4))


def test_lag_only_uses_past_interval_and_delays_onset():
    from rb_phase_total_forecast import total_fold
    t = np.arange(0., 12.5, .5)
    a = np.zeros_like(t)
    b = a.copy()
    b[10:] = 1.
    curve = total_fold(t, a, .8, 6)
    np.testing.assert_allclose(curve[:11], total_fold(t, b, .8, 6)[:11])
    assert curve[2] > total_fold(t, a, .8, 0)[2]
