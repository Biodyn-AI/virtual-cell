import sys
from pathlib import Path
import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_isotope_transfer import occupancy, absolute_bins


def test_independent_occupancy_recovers_increased_and_decreased_binomial_label():
    for source in (0.25, 0.65):
        ref = binom.pmf(np.arange(6), 5, source)
        for dest in (0.15, 0.25, 0.85):
            expected = binom.pmf(np.arange(6), 5, dest)
            np.testing.assert_allclose(
                occupancy(ref, expected[0]), expected, atol=1e-10
            )


def test_absent_channel_and_trivial_label_mass_conserve_total_probability():
    row = {"reference": [0.4, 0.15, 0.25, 0.1, 0.1], "zero": 0.7}
    anchor = {"reference": [0.4, 0.2, 0.4], "zero": 0.3, "observed": [0.3, 0.5, 0.2]}
    pred = absolute_bins(row, [anchor])
    assert np.isclose(pred.sum(), 1) and pred[0] == 0.7
    assert (pred >= 0).all()
    np.testing.assert_allclose(pred[3] / pred[4], 1)
    np.testing.assert_allclose(occupancy([0.2, 0.3, 0.5], 1), [1, 0, 0])
    np.testing.assert_allclose(occupancy([1.0, 0, 0], 0.25), [0.25, 0.5, 0.25])


def test_ordered_transport_matches_margins_and_handles_absent_label_count():
    from repeat_isotope_transport import transition

    origin = np.array([0.1, 0.0, 0.9])
    observed = np.array([0.2, 0.7, 0.1])
    mat = transition(origin, observed)
    np.testing.assert_allclose(origin @ mat, observed, atol=1e-12)
    np.testing.assert_allclose(mat.sum(1), 1)
    np.testing.assert_equal(mat[1], [0.0, 1.0, 0.0])
    assert (mat >= 0).all()
    np.testing.assert_allclose(transition(observed, observed), np.eye(3), atol=1e-10)
