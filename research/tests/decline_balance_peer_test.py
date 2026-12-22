from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_shrinkage_keeps_drugs_equally_weighted_and_rates_nonnegative():
    from decline_balance_peer import slope

    assert slope({"a": [(1, 1)], "b": [(1, -1)] * 10}) == 0
    assert slope({"a": [(1, 2)]}) == 1
    assert slope({"a": [(0, 1)]}) == 0


def test_held_growth_and_other_drug_outcomes_do_not_enter_own_prediction():
    from decline_balance_peer import forecast

    rows = [
        dict(drug=drug, dose=dose, screen=screen, prefix=prefix, observed=outcome)
        for drug in ("X", "Y")
        for dose in (1, 3)
        for screen, prefix, outcome in (("a", -0.3, -0.35), ("b", -0.2, -0.2), ("c", 0, -0.1))
    ]
    original, membership = forecast(rows, "a", "X")
    for row in rows:
        if row["screen"] == "a":
            row["observed"] = 200.0
            if row["drug"] == "Y":
                row["prefix"] = -100.0
    assert forecast(rows, "a", "X") == (original, membership)
    assert membership["training_drugs"] == ["Y"]
    assert membership["donor_screens"] == ["b", "c"]
    assert original[1]["peers"] == pytest.approx(-0.15)
