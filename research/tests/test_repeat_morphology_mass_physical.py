import io

from repeat_morphology_mass_physical import york_early, york_late


def source():
    header = (
        "Frame,Tracking ID,Dry Mass (pg),Area (µm²),Position X (µm),Position Y (µm)"
    )
    frames = [(1, 10), (6, 11), (11, 12), (16, 13), (21, 14), (81, 20)]
    return io.StringIO(
        "version\n"
        + header
        + "\n"
        + "\n".join(f"{f},42,{m},100,2,4" for f, m in frames)
    )


def test_early_native_rows_do_not_reveal_late_measurement():
    info = {
        "site": "York",
        "date": "day",
        "acquisition": "York/day",
        "line": "line",
        "field": "A1_1",
        "well": "A1",
        "drug": "drug",
        "dose_uM": 1,
        "role": "test",
    }
    rows = york_early(source(), info)
    assert len(rows) == 1 and rows[0]["mass4"] == 14 and "target" not in rows[0]
    assert york_late(source(), rows)[0]["mass8"] == 20
