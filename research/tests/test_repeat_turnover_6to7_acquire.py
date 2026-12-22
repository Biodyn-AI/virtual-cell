import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_acquire import assert_range, download_parts


def test_strict_http_content_range_and_short_read():
    assert_range(206, "bytes 9-14/15", b"012345", 9, 14, 15)
    for status, header, body in [
        (200, "bytes 9-14/15", b"012345"),
        (206, "bytes 0-5/15", b"012345"),
        (206, "bytes 9-14/15", b"01234"),
    ]:
        with pytest.raises(ValueError):
            assert_range(status, header, body, 9, 14, 15)


def test_partial_download_restarts_only_after_durable_chunk_verification(tmp_path):
    wire = b"some zero-byte blocks \x00\x00\x00\x00 and some protein metadata"
    out = tmp_path / "source.dat"
    seen = []

    def staged(start, stop):
        seen.append(start)
        if start == 16:
            raise OSError("interrupted network")
        return wire[start : stop + 1]

    with pytest.raises(OSError):
        download_parts(out, len(wire), staged, chunk=8, workers=1)
    assert not out.exists()
    parts = tmp_path / "source.dat.ranges"
    (parts / "0").write_bytes(b"bad")
    requests = []

    def resume(start, stop):
        requests.append(start)
        return wire[start : stop + 1]

    download_parts(out, len(wire), resume, chunk=8, workers=1)
    assert out.read_bytes() == wire and out.with_name("source.dat.sha256").is_file()
    assert 0 in requests and 8 not in requests


def test_http_read_disconnect_is_retried(monkeypatch):
    from unittest.mock import MagicMock

    import repeat_turnover_6to7_acquire as download
    from urllib3.exceptions import ProtocolError

    first = MagicMock()
    first.raw.read.side_effect = ProtocolError("incomplete")
    second = MagicMock()
    for resp in (first, second):
        resp.status_code = 206
        resp.headers = {"Content-Range": "bytes 1-2/4"}
        resp.__enter__.return_value = resp
    second.raw.read.return_value = b"bc"
    calls = iter([first, second])
    monkeypatch.setattr(download.requests, "get", lambda *a, **k: next(calls))
    monkeypatch.setattr(download.time, "sleep", lambda v: None)
    assert download.source_bytes("https://example.test/psm", 1, 2, 4) == (b"bc", 4)


def test_scratch_byte_ranges_leave_only_verified_original_in_archive(tmp_path):
    target = tmp_path / "archive" / "native.raw"
    cache = tmp_path / "bounded"
    cache.mkdir()
    wire = b"observed file"
    download_parts(
        target, len(wire), lambda a, b: wire[a : b + 1], chunk=3, workers=2, cache=cache
    )
    assert target.read_bytes() == wire and list(cache.iterdir()) == []
    assert {p.name for p in target.parent.iterdir()} == {
        "native.raw",
        "native.raw.sha256",
    }


def test_sequential_ftp_resumes_from_verified_stream_position(tmp_path):
    from repeat_turnover_6to7_acquire import download_sequential

    source = b"native_vendor_record"
    observed = []

    def first(stream, start):
        assert start == 0
        stream.write(source[:7])
        raise ConnectionResetError("connection interrupted")

    dest = tmp_path / "archive/source.dat"
    cache = tmp_path / "cache"
    with pytest.raises(ConnectionResetError):
        download_sequential(dest, len(source), first, cache)
    assert not dest.exists()

    def resumed(stream, start):
        observed.append(start)
        stream.write(source[start:])

    download_sequential(dest, len(source), resumed, cache)
    assert observed == [7] and dest.read_bytes() == source
    assert (dest.parent / "source.dat.sha256").is_file() and not list(cache.iterdir())


def test_remote_public_archive_transfer_validates_size_and_resume_position(tmp_path):
    import io

    from repeat_turnover_6to7_acquire import remote_body

    public = b"file-contents"
    local = io.BytesIO()
    remote_body(
        io.BytesIO(f"{len(public)}\n".encode() + public[5:]), local, 5, 5, len(public)
    )
    assert local.getvalue() == public[5:]
    with pytest.raises(ValueError, match="position"):
        remote_body(io.BytesIO(b"13\n"), local, 3, 5, 13)
    with pytest.raises(ValueError, match="size"):
        remote_body(io.BytesIO(b"20\n"), local, 5, 5, 13)
