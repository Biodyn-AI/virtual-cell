import csv

import pytest
from repeat_sparse_count_sources import dose_um, fields_at, group_histories


def test_sum_stable_field_nuclei_and_skip_unrequested_counts(tmp_path):
    p = tmp_path / "plate.csv"
    columns = [
        "plateID",
        "well",
        "field",
        "elapsed_minutes",
        "Drug1",
        "Drug1Concentration",
        "Drug2",
        "n",
        "Cell_NR_count_nuclei",
    ]
    records = [
        ["P", "A1", "1", 1440, "Gemcitabine", "1", "none", 2, 1.5],
        ["P", "A1", "2", 1440, "Gemcitabine", "1", "none", 4, 1],
        ["P", "A1", "1", 2880, "Gemcitabine", "1", "none", 3, 1],
        ["P", "A1", "2", 2880, "Gemcitabine", "1", "none", 6, 1],
        ["P", "A1", "1", 4320, "Gemcitabine", "1", "none", "forbidden", "forbidden"],
    ]
    with p.open("w") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(records)
    early = list(group_histories(fields_at(p, {24, 48}), [24, 48], "21MT1"))
    assert len(early) == 1 and early[0]["count24"] == 7 and early[0]["count48"] == 9
    assert early[0]["dose"] == 0.001 and early[0]["fields"] == "1|2"
    with pytest.raises(ValueError):
        fields_at(p, {72})


def test_krakow_doses_keep_units_and_decimal_separators():
    assert dose_um("0,001 µM") == 0.001 and dose_um("100 nM") == 0.1 and dose_um(0) == 0


def test_frozen_group_roster_rejects_missing_second_site(tmp_path):
    import json

    import numpy as np
    from repeat_sparse_count_sources import digest, verify_forecast_field

    raw = tmp_path / "raw"
    run = tmp_path / "fit"
    raw.mkdir()
    run.mkdir()
    early = [
        {"site": "Kraków", "plate": "P", "line": "L", "drug": "D", "dose": "1"},
        {"site": "Oregon", "plate": "Q", "line": "L", "drug": "D", "dose": "1"},
    ]
    (raw / "early_nuclear_counts.csv").write_text("input")
    (raw / "frozen_source_registry.json").write_text("{}")
    np.savez(
        run / "forecasts.npz",
        site=["Kraków"],
        plate=["P"],
        line=["L"],
        drug=["D"],
        dose=[1.0],
        names=["model", "competitor"],
        values=[[1.0], [2.0]],
    )
    receipt = {
        "early_sha256": digest(raw / "early_nuclear_counts.csv"),
        "source_registry_sha256": digest(raw / "frozen_source_registry.json"),
        "forecast": "forecasts.npz",
        "nominee": "model",
        "files": {"forecasts.npz": digest(run / "forecasts.npz")},
    }
    (run / "f20_joint_numeric_seal.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="positive-dose roster"):
        verify_forecast_field(raw, run, early)


def test_unmeasured_late_krakow_condition_stays_missing(tmp_path):
    import openpyxl
    from repeat_sparse_count_sources import krakow

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "72h"
    for start in [3, 13]:
        for offset, label, value in [
            (-1, None, start),
            (0, "Temperature", "37 °C"),
            (1, "Calcitriol", 0),
            (2, "Gemcitabine", 0 if start == 3 else "1 µM"),
        ]:
            sheet.cell(start + offset, 2, label)
            sheet.cell(start + offset, 3, value)
        for i in range(4):
            sheet.cell(start + 3 + i, 2, f"Repetition {i+1}")
            if i:
                sheet.cell(start + 3 + i, 3, i)
    path = tmp_path / "source.xlsx"
    book.save(path)
    physical = krakow(path, [72])
    assert len(physical) == 8
    assert sum(row["count72"] is None for row in physical) == 2
