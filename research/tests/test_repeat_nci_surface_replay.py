import csv
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts.repeat_nci_surface_replay import verify_outcomes


def example(site="FF"):
    # Interleave two plates in reverse dose order. Include unrelated records
    # that cannot be converted to numbers and a quoted newline inside a field.
    raw, roster = [], []
    ids = np.empty((2, 8), dtype=np.int64)
    values = np.empty((2, 8), dtype=np.float64)
    for i in range(2):
        roster.append(dict(center="", line="A, B", pair="10/2", date="2/6/10",
                           experiment="E", plate=f"0{i}", first="2", second="10"))
    for rank in reversed(range(9)):
        a, b = divmod(rank, 3)
        for i in range(2):
            entry = roster[i]
            row = dict(SCREENER=site, CELLNAME=entry["line"], STUDY="E", PLATE=entry["plate"],
                       TESTDATE=entry["date"], NSC1="2", NSC2="10", VALID="Y",
                       SAMPLE1="03", SAMPLE2="17", CONCUNIT1="M", CONCUNIT2="uM",
                       CONC1=(1e-8, 2e-8, 8e-8)[a], CONC2=(.5, 1., 10.)[b],
                       PERCENTGROWTH="center must never be converted")
            if rank == 4:
                entry["center"] = str(len(raw))
            else:
                slot = rank - int(rank > 4)
                ids[i, slot] = len(raw)
                values[i, slot] = row["PERCENTGROWTH"] = 100.25*i + 8.5*rank - 29.
            raw.append(row)
        raw.append(dict(row, CELLNAME="unrelated\nrecord", CONC1="ignore", PERCENTGROWTH="skip"))
    return raw, pd.DataFrame(roster, index=[10, 5]), ids, values


def source(tmp_path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = tmp_path / "synthetic.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("source.csv", buffer.getvalue())
    return path


@pytest.mark.parametrize("site", ["FF", "FG"])
def test_exact_off_center_values_without_reading_centers(tmp_path, site):
    raw, roster, ids, values = example(site)
    verify_outcomes(source(tmp_path, raw), site, roster, ids, values)


def test_geometry_precedes_any_growth_conversion(tmp_path):
    raw, roster, ids, values = example()
    raw[ids[0, 7]]["PERCENTGROWTH"] = "not numeric"
    raw[int(roster.loc[5, "center"])]["CONC1"] = 1e-8
    with pytest.raises(ValueError, match="geometry"):
        verify_outcomes(source(tmp_path, raw), "FF", roster, ids, values)


def test_reject_ambiguous_source(tmp_path):
    raw, roster, ids, values = example()
    path = source(tmp_path, raw)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("second.csv", "")
    with pytest.raises(ValueError, match="one NCI source"):
        verify_outcomes(path, "FF", roster, ids, values)


@pytest.mark.parametrize(("field", "bad"), [
    ("SCREENER", "FG"), ("CELLNAME", "other"), ("STUDY", "F"), ("PLATE", "0"),
    ("TESTDATE", "changed"), ("NSC1", "10"), ("NSC2", ""), ("VALID", "N"),
    ("SAMPLE1", ""), ("SAMPLE2", "18"), ("CONCUNIT1", "nM"), ("CONCUNIT2", ""),
    ("CONC1", "nan"), ("CONC2", 0), ("CONC1", "9e-8"), ("CONC2", "2"),
])
@pytest.mark.parametrize("center", [True, False])
def test_metadata_including_omitted_center(tmp_path, field, bad, center):
    raw, roster, ids, values = example()
    record = int(roster.iloc[1].center) if center else ids[1, 0]
    raw[record][field] = bad
    with pytest.raises(ValueError):
        verify_outcomes(source(tmp_path, raw), "FF", roster, ids, values)


@pytest.mark.parametrize("flaw", [
    "order", "same ID", "cross duplicate", "center alias", "negative", "shift",
    "absent", "center duplicate", "labels", "pair", "growth", "source growth",
    "nonfinite", "precision", "float ID", "layout", "plate duplicate", "swapped center",
])
def test_reject_invalid_assignments_and_growth(tmp_path, flaw):
    raw, roster, ids, values = example()
    if flaw == "order":
        ids[0, :2] = ids[0, 1::-1]
        values[0, :2] = values[0, 1::-1]
    elif flaw == "same ID":
        ids[0, 1] = ids[0, 0]
    elif flaw == "cross duplicate":
        ids[1, 1] = ids[0, 0]
    elif flaw == "center alias":
        ids[0, 1] = int(roster.iloc[1].center)
    elif flaw == "negative":
        ids[0, 1] = -1
    elif flaw == "shift":
        ids += 1
    elif flaw == "absent":
        ids[0, 1] = len(raw)
    elif flaw == "center duplicate":
        roster.loc[10, "center"] = roster.loc[5, "center"]
    elif flaw == "labels":
        roster = roster.iloc[::-1]
    elif flaw == "pair":
        roster.loc[5, "pair"] = "2/10"
    elif flaw == "growth":
        values[0, 0] = np.nextafter(values[0, 0], np.inf)
    elif flaw == "source growth":
        raw[ids[0, 4]]["PERCENTGROWTH"] = ""
    elif flaw == "nonfinite":
        values[0, 0] = raw[ids[0, 0]]["PERCENTGROWTH"] = np.inf
    elif flaw == "precision":
        values = values.astype(np.float32)
    elif flaw == "float ID":
        ids = ids.astype(float)
    elif flaw == "layout":
        ids, values = ids.T, values.T
    elif flaw == "plate duplicate":
        roster.loc[5, "plate"] = "00"
        for row in raw:
            row["PLATE"] = "00"
    elif flaw == "swapped center":
        center = int(roster.loc[10, "center"])
        roster.loc[10, "center"] = str(ids[0, 3])
        ids[0, 3] = center
    with pytest.raises(ValueError):
        verify_outcomes(source(tmp_path, raw), "FF", roster, ids, values)
