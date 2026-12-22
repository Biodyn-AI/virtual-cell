from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_change_reference_preserves_observed_prefix_and_refits_async_terms():
    from reentry_bj_control_sensitivity import change_reference, PREFIX

    prefix = np.zeros((1, 13))
    fixed = {"last": np.zeros((1, 4)), "relax_6": np.zeros((1, 4)),
             "donor_increment": np.full((1, 4), 2.), "donor_half_return": np.zeros((1, 4)),
             "donor_regression": np.zeros((1, 4)), "dense_recent_two": np.zeros((1, 4))}
    coefficients = np.zeros((5, 4))
    coefficients[0] = [1., 2., 3., 4.]
    changed = change_reference(fixed, np.arange(0., 26., 2.), prefix, np.array([1.]), coefficients)
    np.testing.assert_allclose(changed["last"], 0.)
    np.testing.assert_allclose(changed["donor_regression"], [[1., 2., 3., 4.]])
    np.testing.assert_allclose(changed["donor_half_return"], 1. + .5 * changed["relax_6"])
    np.testing.assert_allclose(changed["dense_recent_two"], 0.)
    assert PREFIX[-1] == 24.


def test_control_scans_are_deposited_and_sorted_by_scan_number():
    from reentry_bj_control_sensitivity import control_sets

    ordered = ["05_0364", "05_0262", "05_0331", "05_0264", "05_0263"]
    design = {name: ("async", -1.) for name in ordered}
    design["05_0332"] = ("serum", 0.)
    sets = control_sets(design)
    assert sets["early"] == ("05_0262", "05_0263", "05_0264")
    assert sets["later"] == ("05_0331", "05_0364")
    assert sets["pooled"] == sets["early"] + sets["later"]
