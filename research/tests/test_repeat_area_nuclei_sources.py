import struct
import pytest

from repeat_area_nuclei_sources import original_directory, eligible_site_clock


def test_future_directory_never_fetches_the_pixel_range():
    calls = []

    def bounds(url, start, size):
        calls.append((start, size))
        assert start == 0 and size == 8
        return b"II*\0" + struct.pack("<I", 40), 40 + 253 * 64

    def ifd(url, pos):
        return {
            256: (4, 1, 16),
            257: (4, 1, 2),
            258: (3, 1, 8),
            259: (3, 1, 1),
            277: (3, 1, 1),
        }, pos + 64

    observed = original_directory("mock", [42, 48], bounds, ifd)
    assert observed["clocks"]["42"]["covered"]
    assert not observed["clocks"]["48"]["covered"]
    assert calls == [(0, 8)]


def test_choose_common_clock_counts_dates_in_each_lab():
    assert eligible_site_clock({"42": 5, "48": 2}, {"42": 3, "48": 4}) == 42
    assert eligible_site_clock({"42": 5, "48": 4}, {"42": 5, "48": 3}) == 48
    assert eligible_site_clock({"42": 2, "48": 2}, {"42": 5, "48": 5}) is None


def test_follow_last_native_directories_through_microscopy_metadata_trailer():
    def bounds(url, start, size):
        return b"II*\0" + struct.pack("<I", 40), 20000

    positions = [40 + 64 * i for i in range(285)]
    # The last four actual planes have a distinct TIFF directory stride.
    positions += [positions[-1] + 70 * i for i in range(1, 5)]

    def read(url, pos):
        if pos not in positions:
            raise ValueError("Unknown native TIFF directory")
        j = positions.index(pos)
        return {
            k: (3, 1, v) for k, v in [(256, 16), (257, 2), (258, 8), (259, 1), (277, 1)]
        }, (positions[j + 1] if j + 1 < len(positions) else 0)

    assert (
        original_directory("mock", [0, 36, 42, 48], bounds, read)["clocks"]["48"]["ifd"]
        == positions[288]
    )
    positions.pop()
    assert not original_directory("mock", [0, 36, 42, 48], bounds, read)["clocks"][
        "48"
    ]["covered"]
