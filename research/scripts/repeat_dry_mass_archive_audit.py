"""Re-download each original York numerical table by exact ZIP member range and independently verify its bytes."""

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from urllib.request import Request, urlopen


def read_range(url, start, size):
    request = Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urlopen(request, timeout=70) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(
            f"bytes {start}-{start + size - 1}/"
        ):
            raise ValueError(f"Unverified HTTP byte range for {url}")
        part = response.read()
        if len(part) != size:
            raise ValueError("Incomplete HTTP range")
        return part


class InnerArchive:
    """Read an inner archive from an outer deflate stream without storing optical images."""

    def __init__(self, response):
        self.response = response
        self.outer = zlib.decompressobj(-15)
        self.pending = b""

    def read(self, size):
        while len(self.pending) < size:
            block = self.response.read(128 * 1024)
            if not block:
                break
            self.pending += self.outer.decompress(block)
        piece, self.pending = self.pending[:size], self.pending[size:]
        return piece


def recover_hash(response, copy_to=None):
    inner = InnerArchive(response)
    while True:
        head = inner.read(30)
        if len(head) != 30 or head[:4] != b"PK\x03\x04":
            raise ValueError("Original nested numeric table missing")
        flags, method = struct.unpack_from("<HH", head, 6)
        crc, compressed, length = struct.unpack_from("<III", head, 14)
        n, extra = struct.unpack_from("<HH", head, 26)
        name = inner.read(n).decode("utf-8")
        inner.read(extra)
        target = name.lower().endswith("featuretable.csv") and "__MACOSX" not in name
        sha = hashlib.sha256()
        actual_crc, actual_length = 0, 0
        if method == 0 and not flags & 8:
            remaining = compressed
            while remaining:
                raw = inner.read(min(remaining, 128 * 1024))
                if not raw:
                    raise ValueError("Truncated nested member")
                remaining -= len(raw)
                if target:
                    if copy_to is not None:
                        copy_to.write(raw)
                    sha.update(raw)
                    actual_crc = zlib.crc32(raw, actual_crc)
                    actual_length += len(raw)
        elif method == 8:
            decoder = zlib.decompressobj(-15)
            while not decoder.eof:
                block = inner.read(128 * 1024)
                if not block:
                    raise ValueError("Truncated inner deflate stream")
                raw = decoder.decompress(block)
                if target:
                    if copy_to is not None:
                        copy_to.write(raw)
                    sha.update(raw)
                    actual_crc = zlib.crc32(raw, actual_crc)
                    actual_length += len(raw)
            inner.pending = decoder.unused_data + inner.pending
            if flags & 8:
                trailer = inner.read(4)
                if trailer == b"PK\x07\x08":
                    trailer = inner.read(4)
                crc, compressed, length = struct.unpack("<III", trailer + inner.read(8))
        else:
            raise ValueError(f"Unrecognized nested source compression {name}")
        if target:
            if actual_length != length or actual_crc != crc:
                raise ValueError(f"Original numerical table CRC mismatch {name}")
            return Path(name).name, sha.hexdigest(), actual_length


def audit_original(job, enrolled, copy_to=None):
    panel, url, _, member, offset, packed_size, _ = job
    head = read_range(url, offset, 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError("Bad original outer archive reference")
    n, e = struct.unpack_from("<HH", head, 26)
    prefix = offset + 30 + n + e
    request = Request(
        url, headers={"Range": f"bytes={prefix}-{prefix + packed_size - 1}"}
    )
    with urlopen(request, timeout=100) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(
            f"bytes {prefix}-{prefix + packed_size - 1}/"
        ):
            raise ValueError("Original archive refused exact member range")
        name, sha, length = recover_hash(response, copy_to)
    expected = enrolled[panel, Path(member).stem]
    if expected["path"].split("__", 1)[-1] != name or sha != expected["source_sha256"]:
        raise ValueError(f"Different table contents {panel}/{name}")
    return {"panel": panel, "member": member, "sha256": sha, "bytes": length}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    jobs = json.loads(args.roster.read_text())
    observed = json.loads(args.registry.read_text())["physical_files"]
    enrolled = {
        (item["panel"], Path(item["path"]).name.split("__")[0]): item
        for item in observed
    }
    for job in jobs[args.start : args.limit]:
        print(json.dumps(audit_original(job, enrolled)), flush=True)
