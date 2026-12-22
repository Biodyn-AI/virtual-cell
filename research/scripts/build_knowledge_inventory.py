#!/usr/bin/env python3
"""Inventory the exact imported models; do not merge their causal mechanisms."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.knowledge import INVENTORY_FORMAT_VERSION, import_sbml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("models/catalog.json"))
    parser.add_argument("--database", type=Path, default=Path("artifacts/knowledge/inventory_v2.sqlite"))
    parser.add_argument("--output", type=Path, default=Path("results/knowledge_inventory.json"))
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    args.database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(args.database)
    records = []
    skipped = []
    for entry in catalog["models"]:
        relative = entry.get("remote_sbml")
        if relative is None:
            skipped.append({"id": entry["id"], "reason": "No SBML representation declared; no automatic format conversion."})
            continue
        source = Path(relative)
        if not source.is_file():
            skipped.append({"id": entry["id"], "reason": "Declared SBML source is not present yet."})
            continue
        if entry.get("sha256"):
            with source.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"Declared source hash differs for {entry['id']}; inventory import refused.")
        records.append(import_sbml(connection, entry["id"], source,
                                    {key: entry[key] for key in
                                     ("repository", "commit", "revision", "derived_from", "license", "context", "representation")
                                     if key in entry}))
    summary = {"database": str(args.database.resolve()), "inventory_format_version": INVENTORY_FORMAT_VERSION,
               "models": records, "skipped": skipped,
               "relationships": connection.execute("SELECT count(*) FROM reaction_participants").fetchone()[0],
               "scope": "Source-preserving model inventory; namespaces remain separate and no causal coupling or new predictive validation is implied."}
    connection.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
