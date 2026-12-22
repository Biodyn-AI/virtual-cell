import pytest
from repeat_label_free_count_sources import bangkok_rows, seattle_rows, wageningen_rows


def test_seattle_enforces_unseen_dates_and_plates():
    pairs = [
        {
            "id": f"{day}_{plate}_{i}",
            "date": day,
            "plate": plate,
            "raw": {"key": "raw"},
            "seg": {"key": "seg"},
        }
        for day, plate in [
            ("20200323", "old"),
            ("20170101", "shared"),
            ("20170102", "shared"),
            ("20170103", "other"),
        ]
        for i in range(4)
    ]
    rows = seattle_rows(pairs, ncal=1, nheld=1)
    assert len(rows) == 6
    assert len({r["group"] for r in rows}) == 2
    assert not any("20200323" in r["field"] for r in rows)
    assert {r["plate"] for r in rows if r["role"] == "calibration"}.isdisjoint(
        r["plate"] for r in rows if r["role"] == "held"
    )
    assert seattle_rows(pairs[::-1], ncal=1, nheld=1) == rows


def test_bangkok_requires_two_readers_and_union_and_preserves_well():
    roots = [
        "raw_images_for_model/brightfield",
        "Annotations/trainval",
        "Annotations/test/Unioned",
        "Annotations/test/Expert1",
        "Annotations/test/Expert2",
    ]
    names = [
        {
            "path": f"CTC_CCA_dataset/{root}/r06c04f{i}p01."
            + ("tiff" if k == 0 else "xml")
        }
        for k, root in enumerate(roots)
        for i in ([1, 2, 3] if k == 0 else [1, 2] if k == 1 else [3])
    ]
    rows = bangkok_rows(names, ncal=1)
    assert len(rows) == 2
    assert all(r["group"] == "r06c04" for r in rows)
    assert next(r for r in rows if r["role"] == "held")["field"] == "r06c04f3p01"
    with pytest.raises(ValueError, match="reader"):
        bangkok_rows(names[:-1], ncal=1)


def test_dapi_pairing_does_not_inspect_signal():
    paths = [
        {"path": f"20231116_1300_mm_A{i}_EXP1_{c}.tif"}
        for i in [1, 2, 3]
        for c in ["DAPI", "BF"]
    ]
    rows = wageningen_rows(paths, ncal=1)
    assert len(rows) == 3 and {r["group"] for r in rows} == {"20231116"}
    assert sum(r["role"] == "held" for r in rows) == 2
