"""Source-semantic, analytic-limit and reference-comparison checks for C01."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from vhcell.autophagy import (
    compare_reference, native_rhs, native_initial_state, simulate_native,
    verify_cached_sources,
)


class AutophagyBaselineTests(unittest.TestCase):
    def test_native_sweep_changes_catenin_but_does_not_change_initial_yap(self):
        np.testing.assert_array_equal(native_initial_state(0.4), [1.0, 0.4, 1.0])

    def test_source_equations_keep_native_output_order_autophagy_catenin_yap(self):
        # Independently evaluated upstream eq1/eq3/eq2 at A=1,C=.5,Y=1.
        derivative = native_rhs(0.0, [1.0, 0.5, 1.0], 0.2, 0.5)
        np.testing.assert_allclose(
            derivative, [-0.2264241117657115, 0.06321205588285577,
                         0.06890850294570183], rtol=1e-13, atol=1e-14,
        )

    def test_zero_yap_feedback_has_exact_autophagy_decay_and_constant_catenin(self):
        times = np.linspace(0.0, 20.0, 41)
        trajectory = simulate_native(0.0, 0.4, times)
        np.testing.assert_allclose(trajectory[:, 1], np.exp(-0.1 * times),
                                   rtol=2e-9, atol=1e-11)
        np.testing.assert_allclose(trajectory[:, 2], 0.4, atol=1e-12)

    def test_zero_catenin_scale_is_rejected_instead_of_dividing_by_zero(self):
        with self.assertRaisesRegex(ValueError, "catenin"):
            simulate_native(0.1, 0.0, [0.0, 1.0])

    def test_near_zero_yap_does_not_gain_large_negative_interpolation_artifacts(self):
        # The first unrestricted DOP853 run undershot by 2.1e-9 in this case.
        trajectory = simulate_native(0.9, 1.0, np.arange(201) / 10)
        self.assertGreaterEqual(float(np.min(trajectory[:, 1:])), -1e-12)

    def test_invalid_times_or_parameters_are_rejected(self):
        for times in ([1.0, 2.0], [0.0, 0.0], [0.0, float("inf")]):
            with self.assertRaises(ValueError):
                simulate_native(0.1, 0.4, times)
        for feedback in (-0.1, float("nan")):
            with self.assertRaises(ValueError):
                simulate_native(feedback, 0.4, [0.0, 1.0])

    def test_reference_comparison_uses_all_states_and_refuses_other_time_grid(self):
        reference = np.array([[0.0, 1.0, 0.4, 1.0], [0.1, 0.9, 0.41, 1.01]])
        self.assertEqual(compare_reference(reference, reference)["max_scaled_error"], 0.0)
        changed = reference.copy()
        changed[1, 2] += 0.01
        self.assertFalse(compare_reference(changed, reference)["passed"])
        changed = reference.copy()
        changed[1, 0] = 0.2
        with self.assertRaisesRegex(ValueError, "time grid"):
            compare_reference(changed, reference)

    def test_source_integrity_refuses_modified_upstream_script(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            (cache / "Script.mw").write_text("modified source")
            with self.assertRaisesRegex(ValueError, "Script.mw"):
                verify_cached_sources(cache)


if __name__ == "__main__":
    unittest.main()
