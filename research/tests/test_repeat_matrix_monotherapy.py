import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from repeat_matrix_monotherapy import expected_growth, geometry_controls, transpose_rich


def test_nci_expectation_includes_negative_growth_and_capped_plateau():
    observed = expected_growth(
        np.array([80, -10, -70, 130]), np.array([50, -20, 50, 90])
    )
    np.testing.assert_array_equal(observed, [40, -20, -70, 90])


def test_transposed_drugs_preserve_corrected_two_drug_surface():
    axes = np.array([99, 68, 23, 100, 92, 56.0])
    rows = expected_growth(axes[:3, None], axes[None, 3:]).ravel()
    x = np.r_[np.delete(rows, 4) + 7, 0.33, 0.71, axes, 300, 150][None, :]
    controls = geometry_controls(x)
    np.testing.assert_allclose(controls["interaction_coons"], rows[4] + 7)
    np.testing.assert_allclose(controls["expected"], rows[4])
    np.testing.assert_equal(transpose_rich(transpose_rich(x)), x)
    np.testing.assert_allclose(
        geometry_controls(transpose_rich(x))["interaction_coons"],
        controls["interaction_coons"],
    )
