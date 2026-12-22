import numpy as np
import pytest
from repeat_erythrocyte_volume_source import check_forecast, physical_units, polish_row


def test_separate_native_week_layout_and_sd():
    assert polish_row("Men", "mcv", 3) == (83, 84)
    assert polish_row("Women", "mcv", 3) == (87, 96)
    assert polish_row("Women", "hct", 3) == (6, 15)


def test_native_units_keep_concentration_and_volume_on_distinct_scales():
    assert physical_units("Krakow", "hct", 55) == pytest.approx(0.55)
    assert physical_units("Berlin", "hct", 0.55) == pytest.approx(0.55)
    assert physical_units("Iceland", "mchc", 335) == pytest.approx(33.5)
    assert physical_units("Berlin", "mcv", 89) == 89
    assert physical_units("Berlin", "mch", None) is None


def test_gate_rejects_reordered_donors_incomplete_banks_and_missing_competitor():
    ids = ["Krakow/Men/1", "Berlin/S4"]
    bank = {
        "ids": np.array(ids),
        "names": np.array(["new", "constant"]),
        "values": np.ones((2, 2)),
    }
    check_forecast(bank, ids, "new")
    for changed in (
        {"ids": bank["ids"][::-1]},
        {"values": np.ones((2, 1))},
        {"names": np.array(["new", "new"])},
    ):
        with pytest.raises(ValueError):
            check_forecast({**bank, **changed}, ids, "new")
