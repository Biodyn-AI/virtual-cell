import numpy as np
import pytest
from repeat_three_clock_munich import packed_image, published_fields


def test_fully_packed_ordered_native_tiff_rows_are_verified():
    tags = {
        256: (3, 1, 3),
        257: (3, 1, 2),
        258: (3, 1, 8),
        259: (3, 1, 1),
        277: (3, 1, 1),
        273: (4, 2, 128),
        279: (4, 2, 136),
        278: (3, 1, 1),
    }
    import struct

    directory = bytearray(144)
    struct.pack_into("<2I", directory, 128, 1000, 1003)
    struct.pack_into("<2I", directory, 136, 3, 3)
    assert packed_image(tags, directory, 0) == (3, 2, 1000, 1006)
    struct.pack_into("<2I", directory, 128, 1000, 1010)
    with pytest.raises(ValueError, match="contiguous"):
        packed_image(tags, directory, 0)


def test_manifest_distinguishes_control_and_untreated_dates():
    root = "https://dmz-sv-irods1.server.physik.lmu.de/x/"
    rows = published_fields(
        [
            root + "data_set_4_ctrl_10min/211215_FN-lines_10min_XY001_nucleus.tif",
            root + "data_set_7_untreated_10min/211124_FN-lines_10min_XY022_nucleus.tif",
            root + "data_set_4_ctrl_10min/211215_FN-lines_10min_XY001_BF.tif",
        ]
    )
    assert [(r["date"], r["role"]) for r in rows] == [
        ("20211124", "untreated"),
        ("20211215", "primary"),
    ]
