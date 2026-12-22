#!/usr/bin/env python3
"""Independently compare the cached headers with the pinned official archive."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request

PIN = "3147391d946bb4b6c68edd901f2add6ac1f31f8c"
ARCHIVE_SHA256 = "0c8c490764f9c2a793133491adca0cd073b73e0bde965c68cbe58d91b5ed4261"
URL = f"https://gitlab.com/libeigen/eigen/-/archive/{PIN}/eigen-{PIN}.tar.gz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/translation/eigen3"))
    parser.add_argument("--output", type=Path, default=Path("results/eigen_provenance_audit.json"))
    args = parser.parse_args()
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read(8 * 1024**2 + 1)
    if len(archive) > 8 * 1024**2 or hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Fresh official archive does not match the pinned bounded acquisition")
    expected = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        for member in handle:
            path = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unexpected archive path")
            if member.isfile() and (str(path).startswith("Eigen/") or str(path).startswith("COPYING.")):
                total += member.size
                if total > 15 * 1024**2 or str(path) in expected:
                    raise ValueError("Archive selection exceeds its bound or duplicates a path")
                expected[str(path)] = hashlib.sha256(handle.extractfile(member).read()).hexdigest()
    manifest = json.loads((args.cache / "source_manifest.json").read_text())
    if (manifest["commit"] != PIN or manifest["archive_sha256"] != ARCHIVE_SHA256
            or manifest["file_sha256"] != expected or manifest["selected_bytes"] != total):
        raise ValueError("Cached manifest differs from the fresh pinned archive")
    for relative, digest in expected.items():
        if hashlib.sha256((args.cache / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Cached input differs from the official archive: {relative}")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "url": URL, "commit": PIN,
              "archive_sha256": ARCHIVE_SHA256, "archive_bytes": len(archive),
              "cached_files_verified": len(expected), "selected_bytes": total,
              "file_map_sha256": hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
              "passed": True, "archive_retained": False, "source_cache_modified": False,
              "scope": "Fresh pinned-archive comparison of every selected header/notice; no biological validation.",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
