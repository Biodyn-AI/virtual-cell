from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_monotone_projection_uses_all_original_weights():
    from decline_balance_shape import monotone

    assert monotone([0, -1, -1.4, -0.3]) == pytest.approx([0, -0.9, -0.9, -0.9])
    assert monotone([-1, -1, -2]) == [-1, -1, -2]


def test_forecast_projects_only_historical_curves():
    from decline_balance_shape import evaluate

    rows = [
        {"screen": s, "drug": "a", "dose": float(d), "observed": y}
        for s, ys in [("1", [0, 0, 0, 0, 0]), ("2", [0, -1, -0.6, -2, -3])]
        for d, y in enumerate(ys, start=1)
    ]
    first = evaluate(rows)
    for r in rows:
        if r["screen"] == "1":
            r["observed"] = 99
    second = evaluate(rows)
    a, b = [[r["predictions"] for r in run["rows"] if r["screen"] == "1"] for run in (first, second)]
    assert a == b
    assert [v["monotone"] for v in a] == pytest.approx([0, -0.8, -0.8, -2, -3])
