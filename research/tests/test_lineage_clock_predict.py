import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_available_donor_clocks_return_probabilities_from_one_receptor_free_input():
    from lineage_clock_predict import phase_forecast

    root = Path(__file__).resolve().parents[1] / "results"
    if not (root / "lineage_clock_h9_donor.json.gz").exists():
        pytest.fail("Missing deployable complete-cycle donor calibration")
    out = phase_forecast(root, "G2", 1.0, "complete_cycles")
    assert 0 <= out["empirical_stage_probability"] <= 1
    assert 0 <= out["direct_donor_probability"] <= 1
    with pytest.raises(ValueError):
        phase_forecast(root, "S", -1, "complete_cycles")


def test_complete_cycle_clock_reports_matched_local_reference_and_empirical_support():
    from lineage_clock_predict import phase_forecast

    root = Path(__file__).resolve().parents[1] / "results"
    for donor in ("complete_cycles", "tracked_population"):
        out = phase_forecast(root, "S", 1.0, donor)
        assert 0 <= out["nearest_stage_probability"] <= 1
        assert out["max_observed_stage_hours"] > 1.0
        with pytest.raises(ValueError, match="donor support"):
            phase_forecast(root, "S", 1e12, donor)
