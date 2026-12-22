import csv
import hashlib
import io
import zipfile

import numpy as np
from numcodecs import Blosc
from repeat_native_growth_source import allowed_hours, labels_from_pack, leiden_fields


def test_leiden_averages_correct_wells_with_two_fields_and_ignores_later_bad_text(
    tmp_path,
):
    raw = tmp_path / "source.txt"
    cols = (
        "treatment",
        "plateID",
        "dose_uM",
        "timeID",
        "locationID",
        "cell_line",
        "variable",
        "value",
    )
    with raw.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(cols)
        for when in (1, 25, 37):
            for field in (1, 2):
                count = 10 * field + when if when != 37 else "unreleased"
                writer.writerow(
                    (
                        "medium",
                        "20200619_Exp266",
                        0,
                        when,
                        f"C03_{field}",
                        "MCF7",
                        "imageCountParentObj",
                        count,
                    )
                )
                writer.writerow(
                    (
                        "17B-estradiol_T1",
                        "20200619_Exp266",
                        1,
                        when,
                        f"C04_{field}",
                        "MCF7",
                        "imageCountParentObj",
                        "unread",
                    )
                )
    groups, fields = leiden_fields(raw, (0, 24))
    assert len(fields) == 4 and len(groups) == 2
    assert [g["count"] for g in groups] == [16.0, 40.0]
    assert all(
        g["physical_group"] == "C03" and g["acquisition"] == "20200619_Exp266"
        for g in groups
    )


def test_native_mask_unions_labels_across_slices_and_counts_only_positive_labels():
    zz = io.BytesIO()
    with zipfile.ZipFile(zz, "w") as pack:
        for i, labels in enumerate(([0, 10, 4, 4], [4, 10, 65535, 10])):
            chunk = bytes(Blosc().encode(np.array(labels, dtype="<u2")))
            digest = hashlib.md5(chunk).hexdigest()
            pack.writestr(digest, chunk)
    zz.seek(0)
    with zipfile.ZipFile(zz) as pack:
        assert labels_from_pack(pack, "<u2", 4) == [4, 10, 65535]


def test_source_scope_is_early_only_unless_explicit_release():
    assert allowed_hours(False) == tuple(range(25))
    assert allowed_hours(True) == (36,)
