import numpy as np
import pytest
from repeat_dense_growth_gate import check_bank, group_id


def test_same_drug_sorts_and_plate_are_distinct():
    common = {
        "site": "London",
        "plate": "biorep1",
        "line": "PEO1",
        "drug": "rucaparib",
        "dose": "8.5",
    }
    assert group_id(dict(common, state="high")) != group_id(dict(common, state="low"))


def test_incomplete_or_unbound_forecasts_cannot_release():
    good = {
        "group_id": np.array(["a", "b"]),
        "names": np.array(["model", "rival"]),
        "values": np.zeros((2, 2)),
        "counts": np.ones((2, 2)),
    }
    check_bank(good, ["a", "b"], "model")
    with pytest.raises(ValueError):
        check_bank(good, ["a", "z"], "model")
    with pytest.raises(ValueError):
        check_bank({**good, "values": np.full((2, 2), np.nan)}, ["a", "b"], "model")


def test_original_clock_missing_is_distinct_from_a_missing_cell_value():
    from repeat_dense_growth_source_audit import verified_value

    present = ("site", "plate", "well", "72")
    second = ("site", "plate", "other", "72")
    absent = ("site", "plate", "off-clock", "72")
    source = {present: 3.0, second: None}
    assert verified_value(source, present, 3.0, "acquired")
    assert verified_value(source, second, None, "acquired")
    assert not verified_value(source, absent, None, "not_acquired")
    for key, number, state in [
        (present, None, "not_acquired"),
        (absent, 0.0, "not_acquired"),
        (absent, None, "acquired"),
    ]:
        with pytest.raises(ValueError):
            verified_value(source, key, number, state)
