"""Study 753. Assign two sets of identifiers without accessing assay measurements."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np


BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
ATLAS = BASE / "2026-12-18-systems-atlas/issued/metadata.npz"
HGNC = BASE / "2026-12-18-systems-cell/sources/hgnc_complete_set.txt"
PINS = {
    ATLAS: "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264",
    HGNC: "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
}
MIN_GENES, MIN_CHROMOSOMES = 10000, 20
SITES = ("Trento", "Karolinska")
FIELDS = ("gene_id", "gene_name", "chromosome")
MISSING = {"", "-", ".", "NA"}
TOKEN = re.compile(r"ENSG[0-9]{11}")
STABLE = re.compile(r"(ENSG[0-9]{11})(?:\.[0-9]+)?")
LOCUS = re.compile(r"(?:chr)?([1-9]|1[0-9]|2[0-2]|X|Y|MT?)(?::([0-9]+)-([0-9]+))?")


@dataclass
class Reference:
    genes: tuple
    chromosome: tuple
    stable: dict
    symbols: dict
    approved: set
    names: dict


def catalog(genes, hgnc_ids, ensembl, chromosomes, records):
    """Check all approved loci for shared stable identifiers and historical names."""
    approved = {}
    owners = defaultdict(set)
    names = defaultdict(set)
    for row in records:
        if row["status"] != "Approved":
            continue
        symbol, key = row["symbol"], row["ensembl_gene_id"]
        if symbol in approved:
            raise ValueError("Repeated approved symbol")
        approved[symbol] = row["hgnc_id"], key
        if key:
            owners[key].add(symbol)
        for label in [symbol, *row["prev_symbol"].split("|"), *row["alias_symbol"].split("|")]:
            if label:
                names[label].add(symbol)
    stable, symbols = {}, {}
    if len(genes) != len(chromosomes) or len(set(genes)) != len(genes):
        raise ValueError("Invalid coding axis")
    for j, (gene, number, key) in enumerate(zip(genes, hgnc_ids, ensembl, strict=True)):
        if approved.get(gene) != (number, key):
            raise ValueError("Atlas and HGNC disagree")
        if TOKEN.fullmatch(key) and owners[key] == {gene}:
            stable[key] = j
        if names[gene] == {gene}:
            symbols[gene] = j
    return Reference(tuple(genes), tuple(chromosomes), stable, symbols, set(approved), dict(names))


def reference():
    for path, digest in PINS.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Unrecognized reference file")
    with np.load(ATLAS, allow_pickle=False) as table, HGNC.open(encoding="utf-8") as stream:
        genes = table["genes"]
        if len(genes) != 19301 or not np.array_equal(np.unique(genes), genes):
            raise ValueError("Unexpected coding order")
        return catalog(genes, table["hgnc_id"], table["ensembl"], table["chromosome"],
                       csv.DictReader(stream, delimiter="\t"))


def concordant(text, expected):
    for part in text.split(";"):
        hit = LOCUS.fullmatch(part.strip())
        if not hit or ("MT" if hit[1] == "M" else hit[1]) != expected:
            return False
        if hit[2] is not None and int(hit[2]) > int(hit[3]):
            return False
    return True


def vector(values):
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError("Expected a one-dimensional vector")
    if not isinstance(values, (tuple, list, np.ndarray)) or not len(values):
        raise ValueError("Expected a nonempty vector")
    if not all(isinstance(item, str) for item in values):
        raise ValueError("Expected strings only")
    return [item.strip() for item in values]


def match_site(packet, ref):
    """Return unique atlas index -> input row and mutually exclusive diagnostics."""
    if set(packet) != set(FIELDS):
        raise ValueError("Expected exactly three identity vectors")
    ids, labels, loci = [vector(packet[k]) for k in FIELDS]
    # Count before any exclusions. Even a bad chromosome cannot disambiguate a duplicate.
    tokens = Counter(k for raw in ids for k in set(TOKEN.findall(raw)))
    names = [set(p.strip() for p in raw.split(";")) for raw in labels]
    occurrences = Counter(k for group in names for k in group)
    local = Counter(ids)
    selected, rejected = {}, Counter()
    for i, (raw, group, locus) in enumerate(zip(ids, names, loci, strict=True)):
        name = next(iter(group)) if len(group) == 1 else None
        if tokens:
            hit = STABLE.fullmatch(raw)
            if not hit or hit[1] not in ref.stable:
                rejected["unsupported_id"] += 1
                continue
            if tokens[hit[1]] != 1:
                rejected["repeated_id"] += 1
                continue
            index = ref.stable[hit[1]]
            gene = ref.genes[index]
            same_key = name and STABLE.fullmatch(name)
            if not (name in MISSING or name == gene or ref.names.get(name) == {gene}
                    or (same_key and same_key[1] == hit[1])):
                rejected["name_conflict"] += 1
                continue
        else:
            if name in MISSING or name not in ref.symbols or (raw in ref.approved and raw != name):
                rejected["unverified_symbol"] += 1
                continue
            if occurrences[name] != 1 or (raw not in MISSING and local[raw] != 1):
                rejected["repeated_symbol_or_id"] += 1
                continue
            index = ref.symbols[name]
        if not concordant(locus, ref.chromosome[index]):
            rejected["chromosome"] += 1
            continue
        if index in selected:
            raise ValueError("Duplicate atlas assignment")
        selected[index] = i
    return selected, dict(mode="ensembl" if tokens else "symbol", input=len(ids), rejected=dict(rejected))


def resolve(packets):
    """Match one design per site. The caller verifies identical Karolinska rosters."""
    if set(packets) != set(SITES):
        raise ValueError("Expected Trento and Karolinska")
    ref = reference()
    matches, diagnostics = {}, {}
    for site in SITES:
        matches[site], diagnostics[site] = match_site(packets[site], ref)
    common = np.array(sorted(matches["Trento"].keys() & matches["Karolinska"].keys()), dtype=np.int64)
    groups = len({ref.chromosome[i] for i in common})
    coverage = {site: len(matches[site]) for site in SITES}
    if len(common) < MIN_GENES or groups < MIN_CHROMOSOMES:
        raise ValueError(f"Insufficient technical coverage {coverage}, common={len(common)}, chromosomes={groups}")
    rows = {site: np.array([matches[site][i] for i in common], dtype=np.int64) for site in SITES}
    return dict(common=common, rows=rows, coverage=coverage, diagnostics=diagnostics)
