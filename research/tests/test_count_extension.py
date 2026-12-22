import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_unit_gain_when_donor_and_recipient_time_courses_differ_only_by_offset():
    from count_extension import estimate_gain

    trace = np.array([0.1, -0.2, -0.5, -0.8])
    assert abs(estimate_gain([(trace, trace - 0.5), (2 * trace, 2 * trace + 1.0)]) - 1) < 1e-12
    assert estimate_gain([(trace, -100 * trace)]) == 0


def test_primary_forecast_inherits_donor_change_and_never_reads_late_recipient():
    from count_extension import predict_drug

    t = np.arange(4, 53, 4)
    d = {float(i): (t, -0.03 * i * t) for i in (1, 2, 3)}
    receiving = {i: (t, y + 0.25) for i, (_, y) in d.items()}
    a = predict_drug(d, receiving)
    for i, (tt, yy) in receiving.items():
        yy[tt > 24] = 9000
    assert a == predict_drug(d, receiving)
    assert abs(a[2]["nearby_gain"] - (0.25 - 48 * 0.06)) < 1e-12


def test_offsets_weight_drugs_equally_even_with_unequal_dose_counts():
    from count_extension import offsets

    rows = [
        {"drug": drug, "pred": {"m": 2.0}, "truth": val}
        for drug, obs in (("A", [1, 1, 1, 9]), ("B", [5]))
        for val in obs
    ]
    assert offsets(rows)["m"] == 1.0


def test_raw_prefix_skips_hidden_counts_before_numerical_conversion(monkeypatch):
    import count_extension as ce

    def row(drug, t, count):
        return {
            "DrugName": drug,
            "Time Point (hr)": t,
            "Small Mol Concentration (uM)": "1",
            ce.COLS[0]: count,
            ce.COLS[1]: "4",
        }

    values = [row("Taxol", "20", "2"), row("Taxol", "48", "hidden"), row("Other", "20", "hidden")]
    monkeypatch.setattr(ce, "records", lambda path, idx: iter(values))
    got = ce.read_counts(None, ["Taxol"], 24)
    assert got["Taxol"][1.0][1].tolist() == [-1]
