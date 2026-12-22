import base64
import hashlib
import zlib

import pytest

from repeat_area_early_source import EARLY, brightfield_frame, eligible_fields


def specimen(channel="brightfield"):
    return {
        "date": "20211206",
        "field": "XY003",
        "channel": channel,
        "role": "primary",
        "url": "https://example.test/field.tif",
        "source": {
            "size": 9999,
            "first_ifd": 108,
            "step": 128,
            "clocks": {
                str(h): {
                    "ifd": 108 + 6 * h * 128,
                    "covered": True,
                    "width": 4,
                    "height": 2,
                }
                for h in (*EARLY, 42, 48)
            },
        },
    }


def test_prefix_reader_only_reads_enrolled_brightfield():
    tags = {k: (3, 1, n) for k, n in [(256, 4), (257, 2), (258, 8), (259, 1), (277, 1)]}
    tags.update({273: (4, 2, 200), 279: (4, 2, 208)})
    import struct

    directory = struct.pack("<4I", 100, 104, 4, 4)
    raw = b"12345678"
    reads = []

    def fetch(url, offset, length):
        reads.append((offset, length))
        return {(200, 16): directory, (100, 8): raw}[offset, length], 9999

    frame = brightfield_frame(specimen(), 0, lambda u, p: (tags, 236), fetch)
    assert frame["sha256"] == hashlib.sha256(raw).hexdigest()
    assert zlib.decompress(base64.b64decode(frame["plane_zlib"])) == raw
    assert reads == [(200, 16), (100, 8)]
    for channel, hour in [("nuclear", 0), ("brightfield", 42), ("brightfield", 48)]:
        with pytest.raises(ValueError, match="early brightfield"):
            brightfield_frame(specimen(channel), hour, None, None)


def test_need_early_observations_and_clock_headers_in_both_channels():
    a, b = specimen(), specimen("nuclear")
    assert eligible_fields([b, a], 42) == [a]
    b["source"]["clocks"]["42"] = {"covered": False}
    assert eligible_fields([a, b], 42) == []
    with pytest.raises(ValueError, match="Duplicate"):
        eligible_fields([a, a], 42)
    assert eligible_fields([a], 42) == []
