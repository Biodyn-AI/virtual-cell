import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_colorado_source import registered_samples


def test_source_masks_separate_native_early_queries_and_independent_standard_mixtures():
    names = []
    for t in (0, 6, 24):
        for r in (1, 2):
            for state in ("normal", "differentiate"):
                start = (
                    f"20230728_iPsc_H2O2_{t}hr_{r}"
                    if state == "normal"
                    else f"20250120_LA_iPSC_Diff_hour{t}R{r}"
                )
                names.extend(start + ext for ext in (".raw", ".pep.xml"))
    listing = {
        "datasetFiles": [
            {"value": "ftp://ftp.jpostdb.org/JPST003556/" + s} for s in names
        ]
    }
    roster = registered_samples(listing)
    assert len(roster) == 24
    assert {r["hour"] for r in roster if r["stage"] == "early"} == {0, 6}
    assert {r["hour"] for r in roster if r["stage"] == "held"} == {24}
    with pytest.raises(ValueError, match="incomplete"):
        registered_samples({"datasetFiles": listing["datasetFiles"][:-1]})
