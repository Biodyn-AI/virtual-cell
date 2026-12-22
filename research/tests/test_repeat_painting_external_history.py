import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_external_history_data import (
    allowed_rows,
    distinct_wells,
    exclusive_roster,
)


def test_local_body_masks_and_well_joins():
    annotations = pd.DataFrame(
        {
            "plate": ["p", "p", "q", "q"],
            "well": ["A01", "A02", "A01", "A02"],
            "id": ["DMSO", "c", "q", "c"],
        }
    )
    pairs, nuclei = allowed_rows(annotations, {"c"}, {"q"}, "inputs")
    assert set(zip(pairs.plate, pairs.well)) == {
        ("p", "A01"),
        ("p", "A02"),
        ("q", "A02"),
    }
    assert len(nuclei) == 4
    truth, nuclei = allowed_rows(annotations, {"c"}, {"q"}, "truth")
    assert truth.id.tolist() == ["DMSO", "q"]
    assert nuclei.empty


def test_physical_duplicates_and_chemistry_exclusions():
    x = pd.DataFrame({"plate": ["p", "p"], "well": ["A01", "A01"], "id": ["x", "x"]})
    assert len(distinct_wells(x)) == 1
    x.loc[1, "id"] = "y"
    with pytest.raises(ValueError, match="conflicting"):
        distinct_wells(x)
    chem = pd.DataFrame(
        {
            "site": [41, 42, 42, 42],
            "id": ["C-A", "C-A", "P-A", "S-A"],
            "connectivity": ["C", "C", "P", "S"],
            "scaffold": ["ring"] * 4,
        }
    )
    roster = exclusive_roster(chem, {"P"})
    assert set(roster.connectivity) == {"C", "S"}
    assert roster.connectivity.is_unique
    pd.testing.assert_frame_equal(roster, exclusive_roster(chem.iloc[::-1], {"P"}))


def test_real_sentinel_is_missing_only_at_servier():
    import pyarrow as pa
    import pyarrow.dataset as ds
    from repeat_painting_external_history_data import project

    labels = pd.DataFrame({"plate": ["p"], "well": ["A01"]})
    for site, names in [
        (41, ["meta_id_plate", "meta_id_well", "cells_areashape_area"]),
        (42, ["Metadata_Plate", "Metadata_Well", "Cells_AreaShape_Area"]),
    ]:
        raw = ds.dataset(
            pa.table(dict(zip(names, [["p", "q"], ["A01", "A01"], [-9999.0, 7.0]])))
        )
        projected, missing = project(raw, site, labels, ["Cells_AreaShape_Area"])
        assert missing == 0
        assert len(projected) == 1
        assert projected.Cells_AreaShape_Area.isna().all() == (site == 41)
