import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_replication_data import headers, historical_clock


def test_solvent_control_is_column_matched_and_pooled_wells_are_preserved():
    feb = (
        "Date Time",
        "Elapsed",
        "0.1% DMSO (A1)",
        "0.5% DMSO (A2)",
        "5-FU 10 µM (B1)",
        "Olaparib 20 µM (B2)",
    )
    got = headers(feb)
    assert got[4] == ("5-Fluorouracil", 10.0, "B1", "DMSO 0.1%")
    assert got[5][-1] == "DMSO 0.5%"
    march = ("Date Time", "Elapsed", "DMSO 0.3% (A1=F1)", "Olaparib 10 µM (A2)")
    assert headers(march)[3][-1] == "DMSO 0.3%"


def test_training_interpolation_uses_drug_administration_clock():
    t0 = datetime(2022, 2, 4, 20, 30)  # noqa: DTZ001 -- same local microscope clock
    dates = [t0 + timedelta(hours=h + 0.5) for h in range(75)]
    idx, left, right, frac = historical_clock(dates, t0)
    np.testing.assert_equal(idx, [24, 48, 72])
    np.testing.assert_equal(left, [23, 47, 71])
    np.testing.assert_equal(right, [24, 48, 72])
    np.testing.assert_allclose(frac, 0.5)
