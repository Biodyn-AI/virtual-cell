import csv
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_fresh_metadata import count


def test_excludes_any_prior_pair_and_plate_and_never_uses_growth(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for site in ("1A", "FF", "FG"):
        pd.DataFrame([{"pair": "1/2", "experiment": "X", "plate": "old"}]).to_csv(
            tmp_path / f"{site}_roster.csv.gz", index=False
        )
    rows = [
        [
            "SCREENER",
            "STUDY",
            "PLATE",
            "CELLNAME",
            "NSC1",
            "NSC2",
            "CONC1",
            "CONC2",
            "VALID",
            "PERCENTGROWTH",
        ]
    ]
    for plate, a, b in [("new", "1", "2"), ("old", "3", "4"), ("new", "5", "6")]:
        for i in [1, 2, 3]:
            for j in [1, 2, 3]:
                rows.append(["FF", "X", plate, "line", a, b, i, j, "Y", "unavailable"])
    with zipfile.ZipFile(source / "ComboDrugGrowth_Nov2017.zip", "w") as archive:
        import io

        stream = io.StringIO()
        csv.writer(stream).writerows(rows)
        archive.writestr("source.csv", stream.getvalue())
    report = count(tmp_path)
    assert report["new_eligible"]["FF/new_pair"]["physical_matrices"] == 2
    assert report["new_eligible"]["FF/new_pair_and_plate"]["physical_matrices"] == 1
    assert report["new_eligible"]["FG/new_pair_and_plate"]["physical_matrices"] == 0
    assert "PERCENTGROWTH" not in report["source_fields_read"]


def test_skip_cross_site_query_center_from_receiving_neighbors():
    import pytest
    from repeat_matrix_fresh_inputs import verify_roles

    def roster(held, first_neighbor):
        return pd.DataFrame(
            [
                {
                    "anchor": False,
                    "center": held,
                    "id": str(held),
                    **{f"r{i}": first_neighbor + i for i in range(8)},
                }
            ]
        )

    verify_roles([roster(20, 0), roster(21, 8)])
    with pytest.raises(ValueError, match="withheld center"):
        verify_roles([roster(20, 0), roster(21, 18)])


def test_combination_outcome_is_rejected_before_measurements_are_accessed():
    import pytest
    from repeat_matrix_control_metadata import single_agent

    with pytest.raises(ValueError, match="combination"):
        single_agent({}, (("drug_a", 1, "M", "lot"), ("drug_b", 2, "M", "lot")))
