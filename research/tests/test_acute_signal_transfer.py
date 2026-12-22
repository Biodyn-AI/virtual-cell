from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_donor_imputation_and_ridge_use_only_training_rows():
    from acute_signal_transfer import ridge

    donors = [[0, 2], [1, None], [2, 2]]
    target = [1, 900]
    assert ridge(donors, [1, 3, 5], target) == pytest.approx(3)
    assert ridge(donors, [1, 3, 5], [2, None]) > 3


def test_normalization_disallows_nonpositive_signals():
    from acute_signal_transfer import log_fold

    assert log_fold(4, 2) == pytest.approx(1)
    assert log_fold(0, 2) is None
    assert log_fold(2, 0) is None


def test_recipient_outcomes_do_not_enter_unconditioned_forecast():
    from acute_signal_transfer import forecasts

    c = ["X", "Y", "Z", "W", "V", "U"]
    basal = {x: {"ErbB1": 2 + i, "Akt": 1 + i} for i, x in enumerate(c)}
    subtypes = dict.fromkeys(c, "TNBC")
    controls = {x: {"pAkt": 50 + i} for i, x in enumerate(c)}
    row = ("HGF", 1, 10, "pAkt")
    values = {x: {row: i, ("EGF", 1, 10, "pAkt"): i + 1} for i, x in enumerate(c)}
    before = forecasts("X", row, values, controls, basal, subtypes, ["ErbB1"])
    values["X"][row] = 1000
    values["X"][("EGF", 1, 10, "pAkt")] += 4
    after = forecasts("X", row, values, controls, basal, subtypes, ["ErbB1"])
    assert before["de_novo"] == after["de_novo"]
    assert before["with_EGF"]["EGF_transfer"] != after["with_EGF"]["EGF_transfer"]
