from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_drug_dose import interpolation, hill_basis
from repeat_drug_dose_data import five_indices


def test_select_dose_by_order_even_on_irregular_or_reversed_grid():
    a = np.array([100.0, 1.0, 10.0, 0.1, 0.01, np.nan])
    assert five_indices(a).tolist() == [4, 3, 1, 2, 0]
    assert five_indices([1.0, 2.0, 3.0, 4.0, 4.0]) is None


def test_interpolation_is_exact_for_a_log_linear_curve_and_contains_no_late_target():
    t = np.array([[0.0, 0.2, 0.7, 0.9, 1.0]])
    u = 1 - t[:, [0, 1, 3, 4]]
    np.testing.assert_allclose(interpolation(t, u), [0.3])


def test_hill_shapes_decrease_with_concentration():
    t = np.tile(np.linspace(0, 1, 5), (2, 1))
    h = hill_basis(t)
    assert h.shape[0] == 2 and h.shape[-1] == 5
    assert np.max(np.diff(h, axis=-1)) <= 0


def test_shape_preserving_interpolation_agrees_with_scipy():
    from scipy.interpolate import PchipInterpolator
    from repeat_drug_dose import cubic

    t = np.array([[0, 0.12, 0.43, 0.70, 1.0], [0, 0.2, 0.4, 0.7, 1.0]])
    u = np.array([[1.1, 0.8, 0.2, 0.01], [0.9, 0.95, 0.8, 0.7]])
    expected = [
        PchipInterpolator(times[[0, 1, 3, 4]], v)(times[2]) for times, v in zip(t, u)
    ]
    np.testing.assert_allclose(cubic(t, u), expected, atol=1e-12)
