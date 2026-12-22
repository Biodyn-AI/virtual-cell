import io

import pytest

from repeat_erk_akt_source_clocks import field_clocks


def test_unique_position_resolves_unreported_well_and_does_not_read_intensity():
    sample = io.StringIO(
        "Image_Metadata_Site,Image_Metadata_T,IMAGING_INTENSITY\n"
        "1,0,unreadable\n1,35,unreadable\n1,70,unreadable\n"
    )
    fields, keys = field_clocks(sample, [{"Position": "1", "Well": "A1"}], 1)
    assert keys == ["Image_Metadata_Site", "Image_Metadata_T"]
    assert fields == [
        {
            "well": "A1",
            "field": "1",
            "first_frame": 0,
            "last_frame": 70,
            "native_clock_rows": {"0": 1, "35": 1, "70": 1},
        }
    ]


def test_repeated_position_requires_explicit_well_in_source():
    design = [{"Position": "1", "Well": a} for a in ("A1", "A2")]
    with pytest.raises(ValueError, match="ambiguous"):
        field_clocks(
            io.StringIO("Image_Metadata_Site,Image_Metadata_T\n1,0\n"), design, 1
        )
    fields, _ = field_clocks(
        io.StringIO(
            "Image_Metadata_Well,Image_Metadata_Site,Image_Metadata_T\nA2,7,0\n"
        ),
        [{"Position": "7", "Well": "A2"}],
        5,
    )
    assert fields[0]["native_clock_rows"] == {"0": 1, "35": 0, "70": 0}


def test_unknown_physical_field_is_rejected():
    with pytest.raises(ValueError, match="unregistered"):
        field_clocks(
            io.StringIO(
                "Image_Metadata_Well,Image_Metadata_Site,Image_Metadata_T\nA1,9,0\n"
            ),
            [{"Position": "1", "Well": "A1"}],
            1,
        )
