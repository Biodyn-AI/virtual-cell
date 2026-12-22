import numpy as np
import pytest
from repeat_native_growth_audit import PRIMARY, compare_original, replay


def test_separate_fields_resample_dates_and_retain_tied_methods():
    packet = {
        "ids": np.array(["a", "b", "c", "d", "e", "f"]),
        "site": np.array(
            ["Seattle", "Seattle", "Leiden", "Leiden", "Leiden", "Leiden"]
        ),
        "role": np.array(["primary"] * 4 + ["vehicle"] * 2),
        "date": np.array(["date1", "date2"] * 3),
        "names": np.array([PRIMARY, "historical/test", "raw/continuation"]),
        "matched_nominee": np.array("historical/test"),
        "truth": np.ones(6),
        "current": np.ones(6),
        "counts": np.array([[1.0] * 6, [1.0] * 6, [2.0] * 6]),
        "values": np.array([[0.0] * 6, [0.0] * 6, [1.0] * 6]),
    }
    check = replay(packet)["panels"]["Seattle/primary"]["count"]
    assert check["mae"][PRIMARY] == check["mae"]["historical/test"] == 0
    assert check["original"]["draws"] == [1.0] * 4
    assert check["full"]["draws"] == check["historical"]["draws"] == [0.0] * 4


def test_independent_originals_require_one_count_on_every_physical_key():
    columns = [
        "site",
        "acquisition",
        "line",
        "physical_group",
        "condition",
        "hour",
        "count",
    ]
    row = ["Leiden", "2020", "MCF7", "C11", "medium", 24, 245.5]
    original = {"columns": columns, "rows": [row]}
    source = [dict(zip(columns, row, strict=True), role="primary")]
    assert compare_original(original, source)["physical_group_hours"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        compare_original({"columns": columns, "rows": [row, row]}, source)
    with pytest.raises(ValueError, match="count"):
        compare_original(original, [dict(source[0], count=246)])
