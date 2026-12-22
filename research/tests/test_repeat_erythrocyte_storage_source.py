import numpy as np
import pytest
from repeat_erythrocyte_storage_source import (
    average_molar,
    check_forecast,
    physical_features,
)


def test_duplicate_bag_measurements_and_missing_values():
    assert average_molar([12.0, None, 14.0]) == (13.0, 2)
    assert average_molar([0, None]) == (0, 1)
    assert average_molar([None, None]) == (None, 0)
    with pytest.raises(ValueError):
        average_molar([-1])


def test_extracellular_volume_and_hematocrit_units():
    assert physical_features(60, percent=True) == pytest.approx((0.6, 0.4))
    assert physical_features(0.6, percent=False) == pytest.approx((0.6, 0.4))
    with pytest.raises(ValueError):
        physical_features(60, percent=False)


def test_release_requires_all_donors_in_order_and_both_physical_outputs():
    ids = ["K/one", "I/three"]
    bank = {
        "ids": np.array(ids),
        "names": np.array(["candidate", "rival"]),
        "targets": np.array(["glucose", "lactate"]),
        "values": np.ones((2, 2, 2)),
    }
    check_forecast(bank, ids, "candidate")
    with pytest.raises(ValueError):
        check_forecast(bank, ids[::-1], "candidate")
    with pytest.raises(ValueError):
        check_forecast({**bank, "values": np.array([[[np.nan]]])}, ids, "candidate")
    with pytest.raises(ValueError):
        check_forecast(
            {**bank, "targets": np.array(["lactate", "glucose"])}, ids, "candidate"
        )


def test_iceland_early_projection_ignores_intermediate_and_future_readings(tmp_path):
    from openpyxl import Workbook
    from repeat_erythrocyte_storage_source import iceland

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "assay"
    sheet.append([None, "time", "D-glucose (exo)", "L-lactate (exo)", "hematocrit"])
    sheet.append(["units", "days", "mM", "mM", "L/L"])
    for start in [3, 11, 19]:
        for offset in range(8):
            row = start + offset
            sheet.cell(
                row, 2, (0.0, 1.0417, 3.0, 7.0417, 10.0, 14.0417, 17.0, 20.9583)[offset]
            )
            for col in (3, 4, 5):
                sheet.cell(row, col, 0.6 if offset in (0, 3) else "unavailable")
    sheet["A3"] = "4 degrees C"
    (tmp_path / "native").mkdir()
    workbook.save(tmp_path / "native/Reykjavik.xlsx")
    roster = list(iceland(tmp_path, targets=False))
    assert len(roster) == 3
    assert all(r["glucose2"] == 0.6 and "glucose3" not in r for r in roster)
