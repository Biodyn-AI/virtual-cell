import hashlib
import pytest
from repeat_three_clock_late import fetch


def test_released_reader_reads_only_the_declared_native_hour_and_checks_stack(
    monkeypatch,
):
    item = {
        "date": "a",
        "field": "f",
        "url": "test",
        "clocks": [
            {"hour": 24},
            {
                "hour": 36,
                "width": 3,
                "height": 3,
                "size": 1000,
                "first_pixel": 500,
                "end": 509,
                "covered": True,
            },
        ],
    }
    seen = []

    def getter(url, start, length):
        seen.append((url, start, length))
        return b"abcabcabc", 1000

    received = fetch(item, getter)
    assert (
        seen == [("test", 500, 9)]
        and received["clocks"][0]["sha256"] == hashlib.sha256(b"abcabcabc").hexdigest()
    )
    with pytest.raises(ValueError):
        fetch(item, lambda *a: (b"abcabcabc", 991))
