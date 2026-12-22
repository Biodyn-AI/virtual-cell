"""Fetch the original, versioned MaxQuant members without downloading a 50 GB study archive."""

import argparse
import hashlib
import json
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# Verified native ZIP offsets, compressed bytes, uncompressed bytes and archive CRC.
ENTRIES = {
    "dundee": (
        "https://ftp.pride.ebi.ac.uk/pride/data/archive/2018/04/PXD009270/txt.zip",
        49581183778,
        157888990,
        646072317,
        2845086779,
        9,
    ),
    "swiss": (
        "https://ftp.pride.ebi.ac.uk/pride/data/archive/2020/06/PXD017159/Silac_ALL.zip",
        127328679,
        28972083,
        151563622,
        2071557548,
        8,
    ),
}


def fetch_annotation(folder):
    url = "https://ftp.pride.ebi.ac.uk/pride/data/archive/2020/06/PXD017159/SILAC_ALL_annotation.csv"
    expected = "fbbf70459b9ad37f4e62c0f3f1148dc6d1738f6700c9de910db133c3196c3ba3"
    dest = folder / "SILAC_ALL_annotation.csv"
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        return
    response = requests.get(url, timeout=(12, 45))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected:
        raise ValueError("Swiss donor annotation differs from the signed source")
    stage = dest.with_suffix(".partial")
    stage.write_bytes(response.content)
    stage.replace(dest)


def fetch(root, site):
    base = root / "source"
    base.mkdir(exist_ok=True, parents=True)
    if site == "swiss":
        fetch_annotation(base)
    url, offset, size, raw_size, crc, method = ENTRIES[site]
    temp = base / f"{site}.compressed.partial"
    with temp.open("wb") as stream:
        stream.truncate(size)

        def block(start):
            n = min(4 * 1024**2, size - start)
            a = offset + start
            b = a + n - 1
            for attempt in range(5):
                try:
                    resp = requests.get(
                        url,
                        params={"a": a, "b": b},
                        headers={"Range": f"bytes={a}-{b}"},
                        timeout=(12, 70),
                        stream=True,
                    )
                    with resp:
                        resp.raise_for_status()
                        if resp.status_code != 206 or not resp.headers[
                            "Content-Range"
                        ].startswith(f"bytes {a}-{b}/"):
                            raise ValueError(f"Bad range header for {site}")
                        chunk = resp.content
                        if len(chunk) != n:
                            raise ValueError("Incomplete package range")
                    os.pwrite(stream.fileno(), chunk, start)
                    break
                except (requests.RequestException, ValueError):
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(5) as pool:
            list(pool.map(block, range(0, size, 4 * 1024**2)))
    if method == 9:
        import inflate64

        inflator = inflate64.Inflater().inflate
    else:
        inflator = zlib.decompressobj(-15).decompress
    target = base / f"{site}_proteinGroups.txt"
    count = 0
    actual = 0
    sha = hashlib.sha256()
    with temp.open("rb") as src, target.with_suffix(".partial").open("wb") as dest:
        for part in iter(lambda: src.read(1024**2), b""):
            body = inflator(part)
            dest.write(body)
            actual = zlib.crc32(body, actual)
            count += len(body)
            sha.update(body)
    if actual != crc or count != raw_size:
        raise ValueError("Original archive member verification failed")
    target.with_suffix(".partial").replace(target)
    temp.replace(base / f"{site}.compressed")
    receipt = {
        "source_zip": url,
        "original_crc": crc,
        "bytes": count,
        "sha256": sha.hexdigest(),
    }
    (base / f"{site}_verified.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(site, count, sha.hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=ENTRIES)
    a = p.parse_args()
    fetch(a.root, a.site)
