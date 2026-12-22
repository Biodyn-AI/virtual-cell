"""Reconcile the registered public files and screen for related accessions."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys

from scripts.collect1106 import verify


def geo_record(study, text):
    fields = defaultdict(list)
    for line in text.splitlines():
        key, sep, value = line.partition(" = ")
        if sep:
            fields[key.removeprefix("!Series_")].append(value)
    relations = sorted(set(re.findall(r"\b(?:GSE|PRJNA|SRP)\d+\b", " ".join(fields["relation"]))))
    samples = set(fields["sample_id"])
    identifiers = {study, *samples, *relations, *("PMID" + n for n in fields["pubmed_id"])}
    record = dict(title=fields["title"][0], institution=fields["contact_institute"][0],
                  listed_samples=len(samples), relations=relations, pubmed=fields["pubmed_id"],
                  url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + study)
    return record, identifiers


def shared_records(identifiers):
    return [dict(studies=[a, b], links=sorted(identifiers[a] & identifiers[b]))
            for a, b in combinations(sorted(identifiers), 2) if identifiers[a] & identifiers[b]]


def catalog(root, lane, batches):
    register = root / "register"
    known = set((register / "known_ids.txt").read_text().splitlines())
    studies, identifiers = {}, {}
    registered = set()
    for batch in batches:
        roster = json.loads((register / (batch + ".json")).read_text())
        for study, names in roster.items():
            for name in names:
                registered.add((study, name + (".mwtab" if lane == "citrate" else "")))
    seen = set()
    for path in sorted((root / lane).glob("*/*.receipt.json")):
        study = path.parent.name
        if study not in studies:
            if lane == "rna":
                record, ids = geo_record(study, (register / (study + ".soft")).read_text())
            else:
                summary = json.loads((register / (study + "_summary.json")).read_text())
                record = dict(title=summary["study_title"], institution=summary["institute"],
                              listed_samples=summary["number_of_samples"], license=summary["license"],
                              url=summary["study_url"])
                ids = {study}
            identifiers[study] = ids
            studies[study] = dict(record, earlier_reference=sorted(ids & known), files=[])
        receipt = json.loads(path.read_text())
        name = path.name.removesuffix(".receipt.json")
        if (study, name) not in registered or name != receipt["file"]:
            raise ValueError(f"Unregistered file {name}")
        if verify(path.with_name(name), receipt["bytes"]) != receipt["sha256"]:
            raise ValueError(f"Checksum disagreement for {name}")
        studies[study]["files"].append(receipt)
        seen.add((study, name))
    if seen != registered:
        raise ValueError(f"Missing files {registered - seen}")
    return dict(records=len(studies), files=len(seen), shared=shared_records(identifiers),
                bytes=sum(f["bytes"] for s in studies.values() for f in s["files"]), studies=studies)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(dict(rna=catalog(root, "rna", ["first", "second", "third", "fourth"]),
                          citrate=catalog(root, "citrate", ["isotope_selection"])), indent=2))
