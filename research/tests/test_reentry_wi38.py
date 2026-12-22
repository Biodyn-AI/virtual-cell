from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_reference_size_factors_remove_independent_library_scaling():
    from reentry_wi38 import log_abundance

    q = np.array([[10., 20.], [40., 80.], [90., 180.], [0., 1.]])
    targets = np.column_stack([q[:, 0] * 4, q[:, 0] * 7])
    original = log_abundance(q, q)
    normalized = log_abundance(q, targets)
    np.testing.assert_allclose(original[:3, 0], normalized[:3, 1])
    np.testing.assert_allclose(original[:3, 1], normalized[:3, 0])


def test_same_weight_empirical_and_kinetic_are_equal_for_perfect_donor_fits():
    from reentry_wi38 import paired_ensembles

    donors = {name: np.array([[v]]) for name, v in (("Chang", 2.), ("Waters", 4.), ("Fan", 8.))}
    donors.update({k + "_fit": v for k, v in list(donors.items())})
    for stimulus, expected in (("Serum", 4.), ("EGF", 4.5), ("FGF", 4.25), ("PDGF", 4.25)):
        paired = paired_ensembles(donors, stimulus)
        np.testing.assert_allclose(paired["empirical"], expected)
        np.testing.assert_allclose(paired["kinetic"], expected)


def test_gu_curve_uses_the_actual_irregular_donor_times():
    from reentry_wi38 import gu_curve

    t = np.array([.5, 1., 2., 4., 8.])
    profiles = {"gene": np.array([2., 5., 10., 20., 80.])}
    actual = gu_curve({"serum": (t, profiles)}, "serum", ["gene"])
    np.testing.assert_allclose(actual, [[15., 50.]])
