"""Identify unambiguous Fan RNA features for use in gene-level predictions."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

from phase_clock_transfer import write_json


def resolve(labels, records):
    approved = set()
    former, aliases = defaultdict(set), defaultdict(set)
    for row in records:
        symbol = row["symbol"]
        approved.add(symbol)
        for field, lookup in (("prev_symbol", former), ("alias_symbol", aliases)):
            for alternative in row[field].split("|"):
                if alternative:
                    lookup[alternative].add(symbol)
    canonical = {label: label for label in labels if label in approved}
    unresolved, candidates = {}, defaultdict(list)
    for label in labels:
        if label in canonical:
            continue
        if re.fullmatch(r"(?:\d{1,2}-[A-Za-z]{3}|[A-Za-z]{3}-\d{1,2})", label):
            unresolved[label] = "date-like source label"
        elif len(former[label]) == 1 and not (aliases[label] - former[label]):
            candidates[next(iter(former[label]))].append(label)
        elif former[label]:
            unresolved[label] = "ambiguous previous symbol"
        else:
            unresolved[label] = "no unique approved or previous symbol"
    for name, features in candidates.items():
        if name in canonical or len(features) != 1:
            unresolved.update({g: "another source feature uses this identity" for g in features})
        else:
            canonical[name] = features[0]
    if len(canonical) + len(unresolved) != len(labels):
        raise ValueError("RNA source labels are duplicated or missing from the identity audit")
    return {"canonical_to_source": canonical, "unresolved": unresolved}


def source_label(mapping, gene):
    if gene in mapping["unresolved"]:
        raise ValueError(f"{gene}: {mapping['unresolved'][gene]}")
    if gene not in mapping["canonical_to_source"]:
        raise ValueError(f"{gene} is unavailable; request a current approved HGNC symbol")
    return mapping["canonical_to_source"][gene]


if __name__ == "__main__":
    from reentry_expression import digest, read_json

    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("donor", "hgnc", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    model = read_json(args.donor)
    with gzip.open(args.hgnc, "rt") as stream:
        mapping = resolve(model["genes"], (r for r in csv.DictReader(stream, delimiter="\t") if r["status"] == "Approved"))
    mapping.update(donor_sha256=digest(args.donor), hgnc_sha256=digest(args.hgnc))
    write_json(args.output, mapping)
    print(json.dumps({"sha256": digest(args.output), "supported": len(mapping["canonical_to_source"]),
                      "unresolved": len(mapping["unresolved"])}))
