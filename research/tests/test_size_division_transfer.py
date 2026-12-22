from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_raw_prefix_ignores_every_later_area_and_unobserved_transition():
    from size_division_transfer import early_inputs
    a = np.tile(np.arange(1., 71.), (2, 1))
    p = early_inputs(a, np.array([10., 60.]), 15, 12)
    a[:, 49:] = np.nan
    q = early_inputs(a, np.array([10., 777.]), 15, 12)
    np.testing.assert_equal(p, q)
    assert p[1, 1] == -1
    assert p[0, 1] == 2.25


def test_empirical_conditioning_uses_available_phase_and_survival():
    from size_division_transfer import conditional_sample
    reference = np.array([[.2, 4., 20.], [.7, 15., 26.], [.9, 13., 24.], [.3, 6., 10.]])
    pred = conditional_sample(reference, .4, -1, 12, size=True, phase=True)
    np.testing.assert_equal(np.sort(pred), [24., 26.])
