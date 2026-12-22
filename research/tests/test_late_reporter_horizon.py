from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_endpoint_correction_and_prior_choice_apply_without_future_values():
    from late_reporter_horizon import continue_forecasts

    prior = {
        "ERK": {"calibrated_donor_gap": 0.01, "receiver_high": 0.03, "no_change": 0.8}
    }
    at24 = {"calibrated_donor_gap": 0.5, "receiver_high": 0.6, "no_change": 0.0}
    later = {"calibrated_donor_gap": 0.45, "receiver_high": 0.4, "no_change": 0.0}
    preds, choice = continue_forecasts(at24, later, 0.51, prior["ERK"])
    assert choice == "calibrated_donor_gap"
    assert preds["past_selected"] == pytest.approx(0.46)
    assert preds["flat_24h"] == pytest.approx(0.51)
    assert preds["corrected_receiver_high"] == pytest.approx(0.31)
