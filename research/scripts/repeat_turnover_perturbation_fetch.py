"""Preserve original peptide assay bytes without opening subject-level quantity fields."""

import argparse
import hashlib
import json
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def fetch(root, site):
    with (root / "metadata" / (site + "_peptide_archive.json")).open() as stream:
        archive = json.load(stream)
    member = archive["members"]["peptides.txt"]
    start = member["offset"]
    total = member["compressed_bytes"]
    area = root / "source"
    area.mkdir(exist_ok=True)
    raw = area / (site + "_peptides.txt")
    receipt = area / (site + "_peptides_source.json")
    if receipt.exists():
        if digest(raw) != json.loads(receipt.read_text())["sha256"]:
            raise ValueError("Frozen peptide source differs")
        return
    chunks = area / (site + "_compressed_ranges")
    chunks.mkdir(exist_ok=True)
    urls = [
        archive["url"].replace(
            "ftp.pride.ebi.ac.uk/pride/data/archive/", "ftp.ebi.ac.uk/pride-archive/"
        ),
        archive["url"],
    ]
    size = 4 * 1024**2
    offsets = list(range(0, total, size))

    def block(offset):
        width = min(size, total - offset)
        a = start + offset
        b = a + width - 1
        path = chunks / str(offset)
        if path.exists() and path.stat().st_size == width:
            return
        for attempt in range(12):
            try:
                with requests.get(
                    urls[attempt % 2],
                    params={"a": a, "b": b, "try": attempt // 2},
                    headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(8, 70),
                ) as reply:
                    reply.raise_for_status()
                    if (
                        reply.status_code != 206
                        or reply.headers.get("Content-Range")
                        != f"bytes {a}-{b}/{archive['archive_bytes']}"
                    ):
                        raise OSError("Incorrect member range")
                    body = reply.content
                    if len(body) != width:
                        raise OSError("Incomplete member range")
                temp = path.with_suffix(".partial")
                temp.write_bytes(body)
                temp.replace(path)
                return
            except (OSError, requests.RequestException):
                if attempt == 11:
                    raise
                time.sleep(min(2 + attempt, 8))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(block, offsets))
    if member["method"] == 8:
        decompress = zlib.decompressobj(-15).decompress
    elif member["method"] == 9:
        import inflate64

        decompress = inflate64.Inflater().inflate
    else:
        raise ValueError("Unrecognized library encoding")
    partial = raw.with_suffix(".partial")
    h = hashlib.sha256()
    crc = 0
    n = 0
    with partial.open("wb") as target:
        for i in offsets:
            with (chunks / str(i)).open("rb") as part:
                for source in iter(lambda: part.read(1024**2), b""):
                    plain = decompress(source)
                    target.write(plain)
                    h.update(plain)
                    crc = zlib.crc32(plain, crc)
                    n += len(plain)
        target.flush()
        os.fsync(target.fileno())
    if (n, crc) != (member["bytes"], member["crc32"]):
        raise ValueError("Recovered member size/CRC differs from central directory")
    partial.replace(raw)
    save_json(
        receipt,
        {
            "archive": archive["url"],
            "member": member["member"],
            "compressed": total,
            "bytes": n,
            "crc32": crc,
            "sha256": h.hexdigest(),
        },
    )
    print(site, n, h.hexdigest(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=("swiss", "dundee"))
    a = cli.parse_args()
    fetch(a.root, a.site)
