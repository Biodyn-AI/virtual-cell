import pytest
from repeat_dense_growth_delayed import delayed_records


def row(plate, well, state):
    return {
        "site": "Vanderbilt-Burnette",
        "plate": plate,
        "well": well,
        "source_clock72": state,
        "group_id": well,
        "role": "primary",
        "eligible": "1",
        "count72": "19" if state == "acquired" else "",
    }


def test_only_authentic_missing_original_clocks_can_join():
    delayed = row("screen3-plate1", "A8", "not_acquired")
    exact = row("screen4-plate1", "B1", "acquired")
    observations = {
        ("Vanderbilt-Burnette", "screen3-plate1", "A8", "72.533333333333303"): 9.0
    }
    projected = delayed_records([exact, delayed], observations)
    assert [(r["well"], r["count_delayed"]) for r in projected] == [("A8", 9.0)]
    with pytest.raises(ValueError):
        delayed_records([exact, delayed], {})
    with pytest.raises(ValueError):
        delayed_records([exact, exact], observations)
    with pytest.raises(ValueError):
        delayed_records([exact, {**delayed, "count72": "9"}], observations)
