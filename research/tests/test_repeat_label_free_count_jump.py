import pytest
from repeat_label_free_count_jump import batch_date, choose_wells, native_refs


def test_first_batch_date_not_scan_date_and_ordinary_focus_only():
    assert batch_date("JUMPCPE-20210709-Run08_20210711_195507") == "20210709"
    assert batch_date("2021_08_23_U2OS_48_hr_run16") == "20210823"
    with pytest.raises(ValueError):
        batch_date("unknown")
    assert native_refs(5, "test", "P", "A01", "1")["image_table"].endswith(
        "/P-A01-1/Image.csv"
    )
    assert native_refs(10, "test", "P", "A01", "1")["image_table"].endswith(
        "/A01/Image.csv"
    )


def test_wells_and_fields_are_clustered_without_using_annotation_sizes():
    rows = [
        {
            "Metadata_Well": f"A{i:02d}",
            "Metadata_Site": str(j),
            "URL_OrigBrightfield": f"s3://b/{i}-{j}.tif",
            "URL_OrigDNA": f"s3://b/{i}-{j}-n.tif",
        }
        for i in range(1, 10)
        for j in [1, 2]
    ]
    a = choose_wells(rows, {f"A{i:02d}" for i in range(1, 8)}, "lab/plate")
    assert len(a) == 6 and len({r["Metadata_Well"] for r in a}) == 6
    assert a == choose_wells(
        list(reversed(rows)), {f"A{i:02d}" for i in range(1, 8)}, "lab/plate"
    )
