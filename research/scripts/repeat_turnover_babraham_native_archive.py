"""Archive original blinded 24-hour instrument files; this step only transfers and hashes bytes."""

import argparse
import fcntl
import json
from pathlib import Path

import requests
from urllib3.exceptions import HTTPError as TransportError

from repeat_turnover_6to7_acquire import download_parts, fetch, source_bytes
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def receive(path, source):
    """Resume the same PRIDE accession on its EMBL-EBI mirror after a transport failure."""
    url = source["ftp"].replace("ftp://", "https://", 1)
    original = "https://ftp.pride.ebi.ac.uk/pride/data/archive/"
    mirror = "https://ftp.ebi.ac.uk/pride/data/archive/"
    try:
        fetch((path, {"bytes": source["bytes"], "url": url}), transport="https")
    except (requests.RequestException, TransportError):
        if not url.startswith(original):
            raise
        fetch(
            (path, {"bytes": source["bytes"], "url": mirror + url[len(original) :]}),
            transport="https",
        )


def small_range_blocks(path, source, request_size=512 * 1024):
    """Keep verified original blocks while rebuilding missing blocks from shorter HTTP replies."""
    url = source["ftp"].replace("ftp://", "https://", 1)
    original = "https://ftp.pride.ebi.ac.uk/pride/data/archive/"
    mirror = "https://ftp.ebi.ac.uk/pride/data/archive/"
    if not url.startswith(original) or request_size <= 0:
        raise ValueError("Expected the registered PRIDE deposit and a positive request size")
    size = source["bytes"]
    _, published_size = source_bytes(url, 0, min(4095, size - 1), size)
    if published_size != size:
        raise ValueError("Original physical instrument length changed")

    def read(start, end):
        pieces = []
        for lo in range(start, end + 1, request_size):
            hi = min(end, lo + request_size - 1)
            try:
                body, _ = source_bytes(url, lo, hi, size)
            except (requests.RequestException, TransportError):
                body, _ = source_bytes(mirror + url[len(original):], lo, hi, size)
            pieces.append(body)
        return b"".join(pieces)

    with path.with_name("." + path.name + ".acquiring").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        download_parts(path, size, read)


def acquire(root, small_ranges=False):
    registration = root / "registration.json"
    plan = json.loads(registration.read_text())
    output = root / "sealed_24h_source"
    output.mkdir(exist_ok=True)
    early = set(plan["physical_runs"]["6"].values())
    late = plan["physical_runs"]["24"]
    if (
        set(late) != set("ABC")
        or len(set(late.values())) != 3
        or early.intersection(late.values())
    ):
        raise ValueError("Ambiguous native physical sources")
    records = {}
    for culture, name in sorted(late.items()):
        entry = plan["raw"][name]
        path = output / name
        if small_ranges:
            small_range_blocks(path, entry)
        else:
            receive(path, entry)
        checksum = digest(path)
        if (
            path.stat().st_size != entry["bytes"]
            or path.with_name(name + ".sha256").read_text().strip() != checksum
        ):
            raise ValueError("Registered instrument source incomplete")
        records[culture] = {
            "name": name,
            "deposited_accession": entry["accession"],
            "bytes": entry["bytes"],
            "sha256": checksum,
            "url": entry["ftp"],
        }
        save_json(output / f"{culture}.json", records[culture])
        print(culture, name, checksum, flush=True)
    save_json(
        output / "byte_inventory.json",
        {
            "source_registration_sha256": digest(registration),
            "runs": records,
            "projection": "sealed instrument bytes only",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--small-ranges", action="store_true")
    args = parser.parse_args()
    acquire(args.root, args.small_ranges)
