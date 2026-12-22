import numpy as np
import pytest

from repeat_hela_stability_transfer import compare_losses


def test_reselects_the_best_earlier_method_for_each_draw():
    losses = np.array([[0, 5, 2], [5, 0, 2]], dtype=float)
    names = ["left", "right", "combined"]
    scores = compare_losses(losses, names, ["left", "right"], [("combined", "left")],
                            ["combined"], np.array(["chr1", "chr2"]), draws=2048)
    paired = scores["paired"]["combined vs left"]
    selected = scores["best_earlier"]["combined"]
    assert paired["gain"] == selected["gain"] == .5
    assert paired["interval"] == [-2., 3.]
    assert selected["interval"] == [-2., .5]


def test_chromosome_draw_retains_all_genes_in_block():
    losses = np.array([[0., 1.], [2., 0.], [4., 1.]])
    report = compare_losses(losses, ["prior", "new"], ["prior"], [("new", "prior")],
                            ["new"], np.array(["X", "X", "X"]), draws=64)
    estimate = 4/3
    np.testing.assert_allclose(report["paired"]["new vs prior"]["interval"], [estimate, estimate])
    with pytest.raises(ValueError):
        compare_losses(losses, ["prior", "new"], ["new"], [], ["new"], ["X"]*3)
