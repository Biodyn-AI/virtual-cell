from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_public_forecasts_match_all_held_doses_and_scored_timepoints():
    from lineage_clock import load
    from rb_growth_gate_predict import measured, palbociclib

    results = ROOT / "results"
    frozen = load(results / "rb_growth_gate_frozen.json.gz")
    fit = load(results / "rb_growth_gate_calibrated.json.gz")
    records = {(r["drug"], r["dose"]): r for r in frozen["records"]}
    reference = frozen["vehicle"]["fractions"]["pRB"][1]
    general = load(results / "rb_growth_gate_scores.json.gz")["grids"]
    for end, group in general.items():
        for row in group["records"]:
            high = records[row["drug"], row["dose"]]["fractions"]["pRB"][1]
            forecast = measured(frozen, high, reference, float(end))
            assert forecast["log2_change"] == pytest.approx(row["predictions"]["pRB"], abs=1e-12)
    challenge = load(results / "rb_growth_gate_calibration_scores.json.gz")["stages"]["leave_one_dose"]
    for end, group in challenge["growth"].items():
        for row in group["rows"]:
            high = records["Palbociclib", row["dose"]]["fractions"]["pRB"][1]
            actual = measured(frozen, high, reference, float(end), palbociclib_assay=True)
            assert actual["log2_change"] == pytest.approx(row["predictions"]["measured_gate"], abs=1e-12)
            for method in ("hill", "native_scaled", "occupancy_scaled", "interpolation"):
                forecast = palbociclib(frozen, fit, row["dose"], float(end), method)
                assert forecast["relative_growth_fold"] == pytest.approx(2 ** row["predictions"][method], abs=1e-12)


def test_range_and_assay_guards():
    from lineage_clock import load
    from rb_growth_gate_predict import measured, palbociclib

    frozen = load(ROOT / "results/rb_growth_gate_frozen.json.gz")
    fit = load(ROOT / "results/rb_growth_gate_calibrated.json.gz")
    for treated, vehicle, end in ((-.01, .7, 41), (.3, 1.1, 48), (float("nan"), .7, 41),
                                  (.4, .7, 35.5), (.4, .7, 40)):
        with pytest.raises(ValueError):
            measured(frozen, treated, vehicle, end)
    for dose, end, method in ((0, 41, "hill"), (.09, 41, "hill"), (.1, 39, "hill"), (.1, 41, "wrong")):
        with pytest.raises(ValueError):
            palbociclib(frozen, fit, dose, end, method)
