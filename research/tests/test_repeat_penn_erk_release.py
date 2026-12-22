import pandas as pd
import pytest
from repeat_penn_erk_release import field_references, official_scope


def test_two_cell_lines_count_as_one_site_with_six_dates():
    rows = pd.DataFrame(
        {
            "site": ["Penn"] * 12,
            "acquisition": [f"d{i}" for i in range(6) for _ in range(2)],
            "field": [f"f{i}" for i in range(12)],
        }
    )
    lines = {f"d{i}": "STE1" if i < 2 else "BEAS2B" for i in range(6)}
    assert official_scope(rows, lines)["physical_dates"] == 6
    with pytest.raises(ValueError, match="six"):
        official_scope(rows.iloc[2:], lines)


def test_same_event_cell_reference_only_compares_different_physical_cells():
    frame = pd.DataFrame(
        {"minute": [10, 10, 20], "track": [1, 4, 1], "response": [1.0, 3.0, 5.0]}
    )
    assert field_references(frame) == 2.0
