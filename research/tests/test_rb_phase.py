import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_rb_pool_projection_counts_bound_molecules_once_and_mono_sites_fractionally():
    from rb_phase import pools
    raw = {k: np.array([v]) for k, v in zip(("pRB", "pRBp", "pRBpp", "pRBc1", "pRBc2"), (20., 7., 2., 10., 7.))}
    projected = pools(raw)
    assert projected["total"] == pytest.approx(46.)
    assert projected["S780"] == pytest.approx(3.)
    assert projected["S807_811"] == pytest.approx(2.)
    assert projected["old_fraction"] == pytest.approx(2 / 29)
    assert projected["S780_fraction"] == pytest.approx(3 / 46)


def test_population_readout_reproduces_anchors_and_stays_bounded():
    from rb_phase import percent
    pred = percent([.01, 2, 8, 1000.], [2., 8.], [4., 75.], "lognormal")
    np.testing.assert_allclose(pred[1:3], [4., 75.], atol=1e-11)
    assert 0 <= pred[0] < 4 < 75 < pred[-1] <= 100
    with pytest.raises(ValueError):
        percent([2.], [3., 3.], [4., 75.], "lognormal")


def test_ensemble_calibration_uses_one_threshold_for_all_pretreatments():
    from rb_phase_score import ensemble_read
    anchors = np.array([[1., 2., 1.5], [8., 7., 10.]])
    out, fitted = ensemble_read(anchors, anchors, [6., 78.])
    np.testing.assert_allclose(out, [6., 78.], atol=1.e-6)
    assert fitted["slope"] > 0
