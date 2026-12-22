#!/usr/bin/env python3
"""Record the exact project code, context and installed-library snapshot for a run."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/execution_manifest.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    patterns = ("src/**/*.py", "scripts/*.py", "tests/*.py", "models/*.json", "contexts/*.json")
    sources = sorted({path for pattern in patterns for path in root.glob(pattern)}
                     | {root / "pyproject.toml", root / "requirements.lock.txt"})
    records = []
    for path in sources:
        # AppleDouble transfer sidecars are filesystem metadata, not Python or
        # model source. Earlier Mac transfers may leave these on the remote.
        if path.is_file() and not path.name.startswith("._"):
            content = path.read_bytes()
            records.append({"path": str(path.relative_to(root)), "bytes": len(content),
                            "sha256": hashlib.sha256(content).hexdigest()})
    disk = shutil.disk_usage(root)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(), "platform": platform.platform(),
        "python": sys.version, "executable": sys.executable,
        "project_sources": records,
        "installed_distributions": sorted(
            ({"name": package.metadata["Name"], "version": package.version}
             for package in importlib.metadata.distributions()), key=lambda package: package["name"].lower()),
        "available_disk_bytes_at_capture": disk.free,
        "scope": "Code/environment snapshot; individual result records remain authoritative for inputs, protocols, solvers and validation claims.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Recorded {len(records)} source/configuration files in {args.output}")


if __name__ == "__main__":
    main()
