"""Resume the registered untreated Penn archive members directly on external storage."""

import argparse
import hashlib
import json
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_member(folder, field, info, fetch, doi):
    output = folder / (field + ".csv.gz")
    receipt = output.with_suffix(".gz.receipt.json")
    if output.exists() and receipt.exists():
        saved = json.loads(receipt.read_text())
        if (
            saved["sha256"] != sha(output)
            or saved["crc"] != info["CRC"]
            or saved["member"] != info["name"]
        ):
            raise ValueError("A completed original source changed")
        return saved
    part = output.with_suffix(".compressed.part")
    with part.open("ab") as stream:
        while stream.tell() < info["compressed"]:
            position = stream.tell()
            n = min(8 * 1024**2, info["compressed"] - position)
            start = info["offset"] + position
            for piece in fetch(start, start + n - 1):
                if stream.tell() + len(piece) > position + n:
                    raise ValueError("Source exceeded the requested byte range")
                stream.write(piece)
                stream.flush()
            if stream.tell() == position:
                raise IOError("Source response was empty")
    if part.stat().st_size != info["compressed"] or info["method"] not in (0, 8):
        raise ValueError("Incorrect stored ZIP member")
    tmp = output.with_suffix(".decoded.part")
    decoder = zlib.decompressobj(-15) if info["method"] == 8 else None
    crc = 0
    with part.open("rb") as stream, tmp.open("wb") as target:
        while piece := stream.read(1024**2):
            decoded = decoder.decompress(piece) if decoder else piece
            target.write(decoded)
            crc = zlib.crc32(decoded, crc)
        if decoder:
            last = decoder.flush()
            target.write(last)
            crc = zlib.crc32(last, crc)
            if not decoder.eof:
                raise ValueError("Truncated original compressed member")
    if tmp.stat().st_size != info["bytes"] or crc != info["CRC"]:
        raise ValueError("Original member failed its published ZIP length or CRC")
    tmp.replace(output)
    saved = {
        "archive": doi,
        "member": info["name"],
        "bytes": info["bytes"],
        "crc": crc,
        "sha256": sha(output),
    }
    receipt.write_text(json.dumps(saved, indent=2) + "\n")
    return saved


def fetch_all(root, original):
    record = json.loads(original.read_text())
    source = record["files"][0]
    wells = json.loads((root / "repro/original_control_registry.json").read_text())

    def work(item):
        field, details = item
        with requests.Session() as session:

            def pieces(start, end):
                with session.get(
                    source["links"]["self"],
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(15, 75),
                ) as response:
                    if response.status_code == 429:
                        time.sleep(
                            max(1, int(response.headers.get("Retry-After", "30")))
                        )
                    response.raise_for_status()
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{source['size']}"
                    ):
                        raise ValueError("Origin returned a different archive range")
                    yield from response.iter_content(64 * 1024)

            for attempt in range(8):
                try:
                    saved = ensure_member(
                        root / "original", field, details, pieces, record["doi"]
                    )
                    print(field, saved["bytes"], saved["sha256"], flush=True)
                    return
                except (requests.RequestException, OSError) as exc:
                    print(field, "network", type(exc).__name__, attempt + 1, flush=True)
                    if attempt == 7:
                        raise
                    time.sleep(min(2**attempt, 25))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(work, wells.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("published_record", type=Path)
    args = p.parse_args()
    fetch_all(args.root, args.published_record)
