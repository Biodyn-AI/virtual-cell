import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_swiss_detection import channels


def test_repeated_group_rows_combined_once_and_nonpositive_intensity_ignored():
    header = [
        "Gene names",
        "Only identified by site",
        "Reverse",
        "Potential contaminant",
        "Ratio H/L run",
        "Intensity L run",
        "Intensity H run",
    ]
    rows = [
        ["A", "", "", "", "", "110", ""],
        ["A", "", "", "", "", "", "8"],
        ["B;C", "", "", "", "1", "11", "12"],
        ["B", "", "", "+", "1", "2", "3"],
        ["C", "", "", "", "0", "nan", "-1"],
    ]
    report = channels(header, rows, ["A", "B", "C"], {(6, "d1"): "run"})
    assert report[6]["ratio_absent"] == {
        "n": 3,
        "light_detected": 1,
        "heavy_detected": 1,
        "light_only": 0,
        "both": 1,
        "none": 2,
    }
