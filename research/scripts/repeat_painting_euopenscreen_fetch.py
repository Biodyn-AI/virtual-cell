"""Retrieve deposited EU-OPENSCREEN well records and plate annotations without opening outcomes."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile
import zlib
import requests

RECORD = "https://zenodo.org/api/records/14776021"


def byte_range(url, start, end):
    reply = requests.get(
        url,
        params={"range_start": start, "range_end": end},
        headers={"Range": f"bytes={start}-{end}"},
        timeout=90,
    )
    reply.raise_for_status()
    if reply.status_code != 206 or not reply.headers.get(
        "Content-Range", ""
    ).startswith(f"bytes {start}-{end}/"):
        raise ValueError("Repository did not provide the requested archive projection")
    return reply.content


def directory(meta):
    size = meta["size"]
    url = meta["links"]["self"]
    tail = byte_range(url, size - 65557, size - 1)
    ptr = tail.rfind(b"PK\x05\x06")
    if ptr < 0:
        raise ValueError("Missing end-of-central-directory record")
    start = struct.unpack("<4s4H2LH", tail[ptr : ptr + 22])[-2]
    segment = byte_range(url, start, size - 1)
    with zipfile.ZipFile(io.BytesIO(segment)) as archive:
        return [
            dict(
                name=i.filename,
                method=i.compress_type,
                bytes=i.file_size,
                compressed=i.compress_size,
                header=i.header_offset + start,
                crc=i.CRC,
            )
            for i in archive.infolist()
        ]


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    rep = requests.get(RECORD, timeout=30)
    rep.raise_for_status()
    (folder / "record.json").write_bytes(rep.content)
    files = {v["key"]: v for v in rep.json()["files"]}
    raw = files["Aggregated_Profiles.zip"]
    dest = folder / raw["key"]
    if not dest.exists():
        part = dest.with_suffix(".partial")
        with (
            requests.get(raw["links"]["self"], stream=True, timeout=90) as reply,
            part.open("wb") as save,
        ):
            reply.raise_for_status()
            for chunk in reply.iter_content(2**20):
                save.write(chunk)
        with part.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "md5").hexdigest()
        if "md5:" + checksum != raw["checksum"]:
            raise ValueError("Published raw MD5 mismatch")
        part.replace(dest)
    with dest.open("rb") as stream:
        if "md5:" + hashlib.file_digest(stream, "md5").hexdigest() != raw["checksum"]:
            raise ValueError("Raw checksum mismatch")
    with zipfile.ZipFile(dest) as archive:
        roster = [
            dict(
                name=i.filename,
                method=i.compress_type,
                bytes=i.file_size,
                compressed=i.compress_size,
                header=i.header_offset,
            )
            for i in archive.infolist()
        ]
    (folder / "archive-index.json").write_text(json.dumps(roster, indent=2))
    annotations = files["Profile_Analysis_Results.zip"]
    for entry in directory(annotations):
        name = entry["name"]
        if not name.startswith("annotations/") or not name.endswith(".csv"):
            continue
        pos = entry["header"]
        payload = byte_range(
            annotations["links"]["self"], pos, pos + entry["compressed"] + 1024
        )
        file_size, extra = struct.unpack_from("<HH", payload, 26)
        begin = 30 + file_size + extra
        raw = zlib.decompress(payload[begin : begin + entry["compressed"]], -15)
        if zlib.crc32(raw) != entry["crc"] or len(raw) != entry["bytes"]:
            raise ValueError(f"Annotation checksum mismatch: {name}")
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    fetch(p.parse_args().folder)
