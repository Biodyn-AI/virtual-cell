"""Study 769. Map technical oxygen assay keys without looking at measurements."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import re

import numpy as np

from scripts import systems_serum_roster as serum


FIELDS = ("gene_id", "gene_name", "gene_type", "raw_label")
SITES = ("Barcelona", "Karolinska")
MIN_GENES, MIN_CHROMOSOMES = serum.MIN_GENES, serum.MIN_CHROMOSOMES
TYPES = serum.MISSING | {"protein_coding", "protein coding", "protein-coding"}
CHROMOSOMES = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
ENTREZ = re.compile(r"[1-9][0-9]*")
SEPARATORS = re.compile(r"[,;|/:+\s]+")


@dataclass
class Reference(serum.Reference):
    entrez: dict


def catalog(base, records):
    """Entrez ownership must be unique across all approved loci, even noncoding ones."""
    owners = defaultdict(set)
    for row in records:
        if row["status"] == "Approved" and ENTREZ.fullmatch(row["entrez_id"]):
            owners[row["entrez_id"]].add(row["symbol"])
    indices = {symbol: i for i, symbol in enumerate(base.genes)}
    entrez = {}
    for key, names in owners.items():
        if len(names) == 1 and (name := next(iter(names))) in indices:
            entrez[key] = indices[name]
    return Reference(**vars(base), entrez=entrez)


def reference():
    base = serum.reference()  # Verifies both pinned files and the entire atlas order.
    with serum.HGNC.open(encoding="utf-8") as stream:
        return catalog(base, csv.DictReader(stream, delimiter="\t"))


def identify(key, ref):
    """Only whole, case-sensitive keys authorize an assignment."""
    stable = serum.STABLE.fullmatch(key)
    if stable:
        return "ensembl", ref.stable.get(stable[1])
    if ENTREZ.fullmatch(key):
        return "entrez", ref.entrez.get(key)
    return "symbol", ref.symbols.get(key)


def agrees(name, i, ref):
    gene = ref.genes[i]
    if name in serum.MISSING or name == gene:
        return True
    # A stable ID can also be the historical alias of a different gene.
    mode, owner = identify(name, ref)
    if mode != "symbol":
        return owner == i
    return ref.names.get(name) == {gene}


def collisions(key, ref):
    """Malformed fields may veto a duplicate but can never supply an assignment."""
    indices = {ref.stable.get(k) for k in serum.TOKEN.findall(key)}
    for part in SEPARATORS.split(key):
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", part):
            part = part.partition(".")[0].lstrip("0")
        indices.add(identify(part, ref)[1])
    indices.discard(None)
    return indices


def technical(site, packet):
    if site not in SITES or set(packet) != set(FIELDS):
        raise ValueError("Unexpected site or technical fields")
    for field in FIELDS:
        serum.vector(packet[field])  # Checks shape and element types before joining.
    for key, name, kind, raw in zip(*(packet[k] for k in FIELDS), strict=True):
        expected = raw.split(",") if site == "Barcelona" and "," in raw else [raw, "", ""]
        if expected != [key, name, kind]:
            raise ValueError("Technical fields disagree with original label")
        yield key.strip(), name.strip(), kind.strip()


def match_site(site, packet, ref):
    rows = list(technical(site, packet))
    claimed = Counter(i for key, _, _ in rows for i in collisions(key, ref))
    selected, rejected, modes = {}, Counter(), Counter()
    for row, (key, name, kind) in enumerate(rows):
        mode, i = identify(key, ref)
        if i is None:
            rejected["unsupported_id"] += 1
            continue
        modes[mode] += 1
        if claimed[i] != 1:
            rejected["repeated_id"] += 1
        elif not agrees(name, i, ref):
            rejected["name_conflict"] += 1
        elif kind not in TYPES:
            rejected["type_conflict"] += 1
        elif ref.chromosome[i] not in CHROMOSOMES:
            rejected["chromosome"] += 1
        else:
            selected[i] = row
    mode = next(iter(modes)) if len(modes) == 1 else ("mixed" if modes else "none")
    return selected, dict(mode=mode, input=len(rows), identifiers=dict(modes), rejected=dict(rejected))


def resolve(packets):
    """Return one shared atlas axis and its input rows in each laboratory."""
    if set(packets) != set(SITES):
        raise ValueError("Expected Barcelona and Karolinska")
    ref = reference()
    matches, diagnostics = {}, {}
    for site in SITES:
        matches[site], diagnostics[site] = match_site(site, packets[site], ref)
    common = np.array(sorted(matches["Barcelona"].keys() & matches["Karolinska"].keys()), dtype=np.int64)
    groups = len({ref.chromosome[i] for i in common})
    coverage = {site: len(matches[site]) for site in SITES}
    if len(common) < MIN_GENES or groups < MIN_CHROMOSOMES:
        raise ValueError(f"Insufficient technical coverage {coverage}, common={len(common)}, chromosomes={groups}")
    rows = {site: np.array([matches[site][i] for i in common], dtype=np.int64) for site in SITES}
    return dict(common=common, rows=rows, coverage=coverage, diagnostics=diagnostics)
