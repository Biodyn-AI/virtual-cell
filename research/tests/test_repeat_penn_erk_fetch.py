import gzip
import zlib

import pytest
from repeat_penn_erk_fetch import ensure_member


def test_resume_at_last_persisted_byte_and_verify_official_source(tmp_path):
    content = gzip.compress(b"track_id,time_in_seconds\n1,0\n")
    compressor = zlib.compressobj(wbits=-15)
    payload = compressor.compress(content) + compressor.flush()
    info = {
        "offset": 200,
        "compressed": len(payload),
        "method": 8,
        "bytes": len(content),
        "CRC": zlib.crc32(content),
        "name": "source.csv.gz",
    }
    (tmp_path / "well.csv.compressed.part").write_bytes(payload[:5])
    calls = []

    def stream(start, end):
        calls.append((start, end))
        yield payload[start - 200 : end - 199]

    stamp = ensure_member(tmp_path, "well", info, stream, "test")
    assert calls == [(205, 199 + len(payload))]
    assert (tmp_path / "well.csv.gz").read_bytes() == content
    assert ensure_member(tmp_path, "well", info, None, "test") == stamp
    (tmp_path / "well.csv.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        ensure_member(tmp_path, "well", info, None, "test")
