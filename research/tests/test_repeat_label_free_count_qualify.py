import pytest
from repeat_label_free_count_qualify import qualify, well_role


def test_original_four_blanks_and_ten_artifacts():
    fields = [f"{row}{col}" for row in "ABCDEFGH" for col in range(1, 13)]
    assert sum(well_role(f) == "blank" for f in fields) == 4
    assert sum(well_role(f) == "artifact" for f in fields) == 10
    assert well_role("H01") == "blank" and well_role("A2") == "artifact"
    assert well_role("G11") == "seeded"
    with pytest.raises(ValueError):
        well_role("Z14")
    rows = [
        {"site": "Wageningen", "field": f, "role": "calibration" if i < 24 else "held"}
        for i, f in enumerate(fields)
    ]
    output = qualify(rows)
    assert len(output["eligible"]) == 82 and len(output["excluded"]) == 14
    assert len(output["eligible_calibration"]) + len(output["eligible_held"]) == 82
    with pytest.raises(ValueError):
        qualify(rows[:-1])
