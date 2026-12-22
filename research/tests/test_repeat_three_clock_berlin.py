import openpyxl
from repeat_three_clock_berlin import examine_book


def test_duplicate_well_and_deviation_column_do_not_join_to_receiving_values(tmp_path):
    p = tmp_path / "20220209_ToD_X.xlsx"
    book = openpyxl.Workbook()
    tab = book.active
    tab.title = "CellNr_1"
    tab.append(["Vessel Name: p1"])
    tab.append(["Metric: Nucleus Count (Per Image)"])
    tab.append(["Cell Type: Example"])
    tab.append(
        [
            "Date Time",
            "Elapsed",
            "0.3% DMSO (A1)",
            "0.3% DMSO (A1)",
            "0.3% DMSO (A2)",
            "drug 1 (A3)",
            "0.3% DMSO (A2) (Std Dev Img)",
        ]
    )
    for k in [0, 12, 24, 36]:
        tab.append([45000 + k / 24, k, 9, 9, 23 + k, 66, 2])
    book.save(p)
    rows, skipped = examine_book(p)
    assert len(rows) == 1 and rows[0]["well"] == "A2"
    assert rows[0]["date"] == "20230315"
    assert rows[0]["samples"] == {"0": 23, "12": 35, "24": 47}
    assert "36" not in rows[0]["samples"]
    assert any("duplicate" in r["reason"] for r in skipped)
