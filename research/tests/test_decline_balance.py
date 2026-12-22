from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_dead_formation_uses_exponential_viable_cell_exposure():
    from decline_balance_model import death_rate

    assert death_rate(100, 100, 4, 28, 24) == pytest.approx(0.01)
    exposure = 24 * (200 - 100) / np.log(2)
    assert death_rate(100, 200, 0, exposure * 0.01, 24) == pytest.approx(0.01)
    assert death_rate(100, 100, 10, 2, 24) == 0
    with pytest.raises(ValueError):
        death_rate(100, 0, 10, 2, 24)


def test_control_calibration_recovers_vehicle_growth_and_retains_arrested_cells():
    from decline_balance_model import matched_treated

    assert matched_treated(0.75, 0.75, 3.2) == pytest.approx(3.2)
    assert matched_treated(0, 0.75, 3.2) == 1.0
    assert matched_treated(0.25, 0.75, 3.2) == pytest.approx(1 + 0.25 * (2.2 / 0.75))


def test_dose_interpolation_is_logarithmic_and_does_not_extrapolate():
    from decline_balance_model import interpolate_dose

    assert interpolate_dose([(1.0, 0.0), (100.0, 2.0)], 10.0) == pytest.approx(1.0)
    assert interpolate_dose([(1.0, 0.0), (100.0, 2.0)], 0.5) is None
    assert interpolate_dose([(1.0, 0.0), (100.0, 2.0)], 100.5) == 2.0


def test_calibration_never_uses_future_receiving_counts():
    from decline_balance_model import prefix_rate

    clocks = np.array([0.0, 6.0, 12.0, 18.0, 23.0, 26.0, 34.0])
    counts = np.exp(clocks * 0.03)
    original = prefix_rate(clocks, counts)
    counts[clocks > 24] = 1.0e8
    assert prefix_rate(clocks, counts) == pytest.approx(original)
    assert original == pytest.approx(0.03, rel=0.002)


def test_released_prediction_reconstructs_every_reviewed_grid_from_external_rates():
    from decline_balance_predict import predict
    from lineage_clock import load

    root = Path(__file__).resolve().parents[1] / "results"
    scores = load(root / "decline_balance_scores.json.gz")
    frozen = load(root / "rb_growth_gate_frozen.json.gz")
    for hour, grid in scores["grids"].items():
        for row in grid["rows"]:
            observed = predict(scores, frozen, row["drug"], row["dose"], float(hour), row["screen"])
            for method in ("peers", "pRB_minus_dye", "donor_net"):
                assert observed[method] == pytest.approx(row["predictions"][method])
    with pytest.raises(ValueError, match="dose"):
        predict(scores, frozen, "Paclitaxel", 1000, 41.0)
    with pytest.raises(ValueError, match="clock"):
        predict(scores, frozen, "Paclitaxel", 0.1, 70.0)


def test_prediction_projects_only_eligible_historical_acquisitions():
    from decline_balance_predict import predict
    from lineage_clock import load

    root = Path(__file__).resolve().parents[1] / "results"
    scores = load(root / "decline_balance_scores.json.gz")
    frozen = load(root / "rb_growth_gate_frozen.json.gz")
    shape = load(root / "decline_balance_shape_scores.json.gz")
    for hour, grid in shape["grids"].items():
        for row in grid["rows"]:
            forecasts = predict(scores, frozen, row["drug"], row["dose"], float(hour), row["screen"])
            assert forecasts["monotone_peers"] == pytest.approx(row["predictions"]["monotone"])
