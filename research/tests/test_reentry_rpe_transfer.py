import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_direct_transfer_uses_matched_clocks_without_receiving_labels():
    from reentry_rpe_transfer import donor_curves
    curves = donor_curves([12, 18, 24], [0, 18, 30], [11, 12, 16, 20, 26])
    assert curves["other_lab_interpolated"] == pytest.approx([0, 0, 12, 22, 30])
    assert curves["other_lab_nearest"] == pytest.approx([0, 0, 18, 18, 30])
    assert curves["other_lab_mean"] == pytest.approx([16] * 5)


def test_late_scores_use_only_the_two_registered_anchors():
    from reentry_rpe_transfer import score_panel
    t = [12, 14, 16, 18, 24]
    a = score_panel(t, [1, 99, 5, 7, 13], {"linear": np.array(t) - 8})
    assert a["two_anchors_12_16"]["clocks"] == [18, 24]
    assert a["two_anchors_12_16"]["scores"]["receiving_linear_clipped"]["MAE_pp"] == 0
    assert a["two_anchors_12_16"]["scores"]["linear_anchored"]["MAE_pp"] == 0


def test_measured_starting_cohorts_conserve_cells_and_count_two_daughters():
    from reentry_initial_state import resident, mixture
    t = [0, 1, 20]
    # All residual G2/M cells finish their two-hour compartment by hour 20.
    r = resident(np.array([[5., 4., 1., 1.]]),t,"progress_then_G1")
    assert r["G2M"][0] == pytest.approx([0,1,1])
    assert r["G2M"][2] == pytest.approx([0,0,2])
    baseline = np.array([[0,0,1],[.2,.1,1],[.3,.2,1]])
    mixed = mixture(baseline,r,.10,.15,0)
    assert mixed[0] == pytest.approx([.10,.15])
    assert mixed[-1] == pytest.approx([0,0])


def test_public_predictor_preserves_measured_time_zero_and_limits():
    from predict_reentry_initial_state import predict
    fit = Path(__file__).resolve().parents[1]/"results/reentry_initial_state_frozen.json.gz"
    sample = predict(fit,[0,12],4.,9.,"stationary")
    assert sample["S_percent"][0] == pytest.approx(4.)
    assert sample["G2M_percent"][0] == pytest.approx(9.)
    with pytest.raises(ValueError):
        predict(fit,[74],4.,9.,"stationary")
