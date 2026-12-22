"""Study 864. Independently re-read the source, reassign probes and replay every tissue summary."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np


def pinned(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {path.name}")
    return path


def equal(left, right):
    if not np.array_equal(left, right):
        raise ValueError("Reference record mismatch")


def mapping(genes, hgnc, annotations):
    positions = {x:i for i,x in enumerate(genes)}
    owners = defaultdict(set)
    aliases = defaultdict(set)
    for record in hgnc:
        if record["status"] == "Approved":
            symbol = record["symbol"]
            owners[record["entrez_id"]].add(symbol)
            for alias in (symbol + "|" + record["alias_symbol"] + "|" + record["prev_symbol"]).split("|"):
                aliases[alias].add(symbol)
    assignment = {}
    for row in csv.DictReader(annotations, delimiter="\t", quoting=csv.QUOTE_NONE):
        key = row["ID"]
        if key == "!platform_table_end":
            return assignment
        number, name = row["Gene ID"], row["Gene symbol"]
        if (re.fullmatch(r"[0-9]+_(?:[afgirs]_)?at", key)
                and re.fullmatch(r"[1-9][0-9]*", number) and len(owners[number]) == 1):
            approved, = owners[number]
            if approved in positions and (name == approved or (
                    name not in ("", "-", ".", "NA") and aliases[name] == {approved})):
                assignment[key] = positions[approved]
    raise ValueError("No end marker")


def check_source(stream, packet, expected_rows):
    reader = csv.reader(stream, delimiter="\t")
    labels = {}
    for row in reader:
        if row == ["!series_matrix_table_begin"]:
            break
        if row:
            labels[row[0]] = row[1:]
    samples = list(packet["samples"])
    equal(labels["!Sample_geo_accession"], samples)
    equal(labels["!Sample_platform_id"], ["GPL570"] * len(samples))
    equal(labels["!Series_geo_accession"], ["GSE3526"])
    equal([s.rsplit("_", 1)[0].replace("_", " ") for s in labels["!Sample_title"]], packet["sample_tissue"])
    equal(next(reader), ["ID_REF", *samples])
    lookup = {name:i for i,name in enumerate(packet["probe_id"])}
    seen = set()
    for row in reader:
        if row == ["!series_matrix_table_end"]:
            equal(len(seen), expected_rows)
            equal(len(lookup), 0)
            return
        equal(len(row), 1 + len(samples))
        key = row[0]
        if key in seen:
            raise ValueError("Duplicate probe")
        seen.add(key)
        if key in lookup:
            equal([float(v) for v in row[1:]], packet["rma"][lookup.pop(key)])
    raise ValueError("Incomplete matrix")


def median(block):
    ordered = np.sort(block, axis=1)
    n = ordered.shape[1]
    return (ordered[:, n//2] + ordered[:, (n-1)//2]) / 2


def check_profiles(packet, profiles):
    ids = packet["atlas_index"]
    n = len(profiles["genes"])
    by_gene = [[] for _ in range(n)]
    standard = np.zeros(n, dtype=int)
    for j, gene in enumerate(ids):
        by_gene[gene].append(j)
        if re.fullmatch(r"[0-9]+_at", packet["probe_id"][j]):
            standard[gene] += 1
    counts = np.array(list(map(len, by_gene)))
    equal(counts, profiles["probe_count"])
    equal(standard, profiles["standard_count"])
    memberships = defaultdict(list)
    for i, tissue in enumerate(packet["sample_tissue"]):
        memberships[tissue].append(i)
    tissues = sorted(memberships)
    equal(tissues, profiles["tissues"])
    equal([len(memberships[key]) for key in tissues], profiles["n_samples"])
    for key in ("rma", "spread", "variability"):
        equal(profiles[key].shape, (n, len(tissues)))
        if not np.isnan(profiles[key][counts == 0]).all():
            raise ValueError("Filled unavailable gene")
    # Rectangular groups permit independent sorting along the probe and sample axes.
    for width in set(counts) - {0}:
        group = np.flatnonzero(counts == width)
        for start in range(0, len(group), 512):
            genes = group[start:start+512]
            rows = packet["rma"][[by_gene[g] for g in genes]]
            centers = median(rows)
            within = median(np.abs(rows - centers[:, None, :]))
            for col, key in enumerate(tissues):
                indices = memberships[key]
                values = centers[:, indices]
                pooled = median(values)
                equal(pooled, profiles["rma"][genes, col])
                equal(median(within[:, indices]), profiles["spread"][genes, col])
                equal(median(np.abs(values - pooled[:, None])), profiles["variability"][genes, col])


def run(root, issued_pin, source_pin):
    folder = Path(root)
    base = folder.parents[1]
    release = folder / "issued"
    receipt = json.loads(pinned(release/"issued.json", issued_pin).read_text())
    source = pinned(folder/"source/GSE3526_series_matrix.txt.gz", source_pin)
    equal(receipt["source"]["sha256"], source_pin)
    atlas = pinned(base/"analyses/2026-12-18-systems-atlas/issued/metadata.npz",
                   "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264")
    hgnc = pinned(base/"analyses/2026-12-18-systems-cell/sources/hgnc_complete_set.txt",
                  "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea")
    platform = pinned(base/"backups/2026-11-19T142151Z-rna-kinetics/assay-sources/early-rna-challenges/GPL570.annot.gz",
                      "d7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394")
    def load(name):
        with np.load(pinned(release/name, receipt["files"][name]), allow_pickle=False) as arrays:
            return dict(arrays)
    profiles, packet = load("profiles.npz"), load("probes.npz")
    with np.load(atlas, allow_pickle=False) as axis:
        for key in ("genes", "chromosome"):
            equal(profiles[key], axis[key])
    with gzip.open(platform, "rt") as lines, hgnc.open() as records:
        for line in lines:
            if line.strip() == "!platform_table_begin":
                break
        owners = mapping(profiles["genes"], csv.DictReader(records, delimiter="\t"), lines)
    equal(sorted(owners), packet["probe_id"])
    equal([owners[p] for p in sorted(owners)], packet["atlas_index"])
    with gzip.open(source, "rt") as stream:
        check_source(stream, packet, 54613)
    check_profiles(packet, profiles)
    equal(profiles["tissues"], receipt["tissues"])
    equal(profiles["n_samples"], receipt["samples"])
    equal(receipt["genes"], len(set(owners.values())))
    equal(receipt["standard_genes"], np.count_nonzero(profiles["standard_count"]))
    checks = dict(study=864, issued=issued_pin, source=source_pin, files=receipt["files"],
                  retained_measurements=packet["rma"].size, tissues=len(profiles["tissues"]),
                  mammary_index=receipt["tissues"].index("mammary gland"), genes=receipt["genes"],
                  summary_entries=3*profiles["rma"].size, exact=True)
    path = folder / "verification.json"
    with path.open("x") as stream:
        print(json.dumps(checks, indent=2), file=stream)
    print("Verified", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    run(*sys.argv[1:])
