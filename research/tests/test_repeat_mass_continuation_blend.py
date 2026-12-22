import numpy as np
from repeat_mass_continuation_blend import levels, simplex


def test_identical_forecasts_preserve_equal_weights():
    p = np.tile([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]], (4, 1))
    np.testing.assert_allclose(simplex(p, [0, 1] * 4, np.ones(8)), np.ones(3) / 3)


def test_brier_stack_can_drop_a_harmful_component():
    p = np.array([[0.02, 0.92], [0.98, 0.08]] * 5)
    w = simplex(p, [0, 1] * 5, np.ones(10))
    assert w[0] > 0.999 and w[1] >= 0
    np.testing.assert_allclose(w.sum(), 1)


def test_half_local_is_the_equal_average_of_two_weight_vectors():
    p = np.array([[0.1, 0.9], [0.9, 0.1]] * 3)
    labels = [0, 1, 0, 1, 1, 0]
    sites = np.array(["A"] * 4 + ["B"] * 2)
    modes = levels(p, np.array(labels), np.ones(6), sites)
    for site in ("A", "B"):
        np.testing.assert_allclose(
            modes[site]["half_local"],
            (modes[site]["local"] + modes[site]["pooled"]) / 2,
        )
    assert modes["A"]["local"][0] > 0.99
    assert modes["B"]["local"][1] > 0.99
