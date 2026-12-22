from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hms48_source_transfer import match_dose, time_ratio


def test_match_only_close_same_compound_with_symmetrical_log_tolerance():
    available = [("Dasatinib", .031667), ("Dasatinib", .1), ("Trametinib", .01)]
    assert match_dose(("Dasatinib",.031623), available) == ("Dasatinib",.031667)
    assert match_dose(("Trametinib",.031623), available) is None


def test_rolling_targets_interpolate_each_actual_plate_clock_and_average_wells():
    plate = {20.: {"A":[1,3], "B":[6]}, 28.: {"A":[6,6], "B":[8]}, 48.: {"A":[12], "B":[10]}}
    # 24 h is halfway between the well-weighted values 4.0 and 7.0.
    assert time_ratio({"P": plate}) == pytest.approx(11./5.5)
    with pytest.raises(ValueError):
        time_ratio({"P": {20.: {"A": [1]}, 28.: {"A": [1]}}})
