"""Small analytical controls cover peer leakage, repeat dispersion, dose monotonicity and growth scaling."""

import numpy as np
from repeat_drug_single_prior import summarize_cell, peer_shrink, monotone_three, growth


def test_peer_exclusion_and_sparse():
    summary = {
        k: summarize_cell(v)
        for k, v in {"a": [[999.0, 1.0]], "b": [[1.0, 2.0]], "c": [[3.0, 2.0]]}.items()
    }
    np.testing.assert_array_equal(peer_shrink([7.0, 5.0], summary, "a")[0], [7.0, 5.0])
    summary["d"] = summarize_cell([[5.0, 2.0]])
    fitted, peer, tau, sigma, n, r, w = peer_shrink([7.0, 5.0], summary, "a")
    np.testing.assert_array_equal(peer, [3.0, 2.0])
    np.testing.assert_array_equal(w, [0.5, 0.5])
    np.testing.assert_array_equal(fitted, [5.0, 3.5])
    assert n == 3 and r == 0
    summary["a"] = summarize_cell([[-999.0, -200.0]])
    np.testing.assert_array_equal(peer_shrink([7.0, 5.0], summary, "a")[0], fitted)


def test_plate_replicates_and_normalization():
    pairs = {
        k: summarize_cell([[v, 0.0], [v + 2, 0.0]])
        for k, v in zip("abc", (0.0, 2.0, 4.0))
    }
    _, _, tau, sigma, n, r, w = peer_shrink([4.0, 0.0], pairs, "receiver")
    np.testing.assert_allclose(tau, [1.4826 * 2.0, 0])
    np.testing.assert_allclose(sigma, [2 / 0.9539, 0])
    np.testing.assert_allclose(w, [tau[0] ** 2 / (tau[0] ** 2 + sigma[0] ** 2), 0.5])
    assert n == r == 3
    np.testing.assert_allclose(
        [growth(-np.log(2.0), np.log(2)), growth(np.log(3), np.log(2))], [-50, 200]
    )


def test_three_dose_projection():
    np.testing.assert_array_equal(
        monotone_three([10.0, 30.0, 18.0]), [20.0, 20.0, 18.0]
    )
    np.testing.assert_array_equal(monotone_three([20.0, 5.0, 40.0]), [65.0 / 3] * 3)
    np.testing.assert_array_equal(
        monotone_three([105.0, 80.0, -9.0]), [105.0, 80.0, -9.0]
    )
