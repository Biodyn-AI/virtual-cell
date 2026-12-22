"""Study 684. Stage only paired RNA and ribosome evidence from Rothenberg Table S5."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from lxml import etree
import numpy as np


MINUTES = (30, 60, 90)
ARMS = ("PBS", "EGF")
REPS = ("A", "B")
PINS = {
    "s5": "bf8cf24628298f525c2fb939cb2367d59d5c48150eccc0906987472087b65d45",
    "design": "4cc98527ff7f0288d58708555a3505ede908d5d8f514b842f1c5dfadb2658515",
    "header": "403265d2c6435a0e566db6170d8d54207b58adfaff8be8c47dfe7547682b5ccb",
    "plan": "2742bc74e42df58b1b7ee8a6e56b607ddb2ffd44b3fc9399f90d81d8263c3aca",
    "atlas": "76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62",
    "metadata": "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264",
    "hgnc": "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names(catalog, genes):
    """Match retired symbols only if uniquely supported across the whole HGNC catalog."""
    previous, alias, ensembl = defaultdict(set), defaultdict(set), defaultdict(set)
    approved = set()
    for row in catalog:
        if row["status"] != "Approved":
            continue
        name = row["symbol"]
        approved.add(name)
        for label in row["prev_symbol"].split("|"):
            previous[label].add(name)
        for label in row["alias_symbol"].split("|"):
            alias[label].add(name)
        if row["ensembl_gene_id"]:
            ensembl[row["ensembl_gene_id"]].add(name)
    index = {name:i for i, name in enumerate(genes)}
    if not set(index) <= approved or len(index) != len(genes):
        raise ValueError("Invalid 622 coding axis")
    mapping = index.copy()
    for key, hits in previous.items():
        if key and key not in approved and len(hits | alias[key]) == 1 and hits <= index.keys():
            mapping[key] = index[next(iter(hits))]
    for key, hits in ensembl.items():
        if len(hits) == 1 and hits <= index.keys():
            mapping[key] = index[next(iter(hits))]
    return mapping


def resolve(raw, mapping):
    if not isinstance(raw, str):
        return None
    pieces = raw.strip().split("|")
    if len(pieces) > 2 or (len(pieces) == 2 and not any(p.startswith("ENSG") for p in pieces)):
        return None
    found = {mapping.get(re.sub(r"^(ENSG\d{11})\.\d+$", r"\1", s)) for s in pieces}
    return next(iter(found)) if len(found) == 1 else None


def read_rows(book, sheet, strings):
    """XML stream ignores the significance sheet, unrelated supplements and calculation errors."""
    if sheet not in (1, 2, 3):
        raise ValueError("Not a registered assay sheet")
    width = 10 if sheet == 3 else 23
    with book.open(f"xl/worksheets/sheet{sheet}.xml") as f:
        for _, row in etree.iterparse(f, events=("end",), tag="{*}row", resolve_entities=False):
            values = [None] * width
            for cell in row:
                if not cell.tag.endswith("c"):
                    continue
                column = ord(cell.get("r")[0]) - 65
                # Skip intermediates relative to PBS30. The same-time ratio is sufficient.
                if sheet != 3 and 8 <= column < 20 and int(row.get("r")) > 2:
                    continue
                kind, raw = cell.get("t"), cell.findtext("{*}v")
                if not raw or kind == "e":
                    continue
                values[column] = strings[int(raw)] if kind == "s" else float(raw)
            row.clear()
            while row.getprevious() is not None:
                del row.getparent()[0]
            yield values


def numeric(values):
    parsed = np.array([np.nan if x in (None, "NA", "NaN", "") else float(x) for x in values])
    if np.isinf(parsed).any():
        raise ValueError("Infinite source measurement")
    return parsed


def read_assay(rows, mapping, n):
    tpm = np.full((2, 2, 3, n), np.nan)
    author = np.full((2, 3, n), np.nan)
    counts = np.zeros((2, n), dtype=int)
    unknown = 0
    for row in rows:
        k = REPS.index(row[0])
        i = resolve(row[1], mapping)
        if i is None:
            unknown += 1
            continue
        counts[k, i] += 1
        tpm[k, :, :, i] = numeric(row[2:8]).reshape(2, 3)
        author[k, :, i] = numeric(row[20:23])
    if (tpm < 0).any():
        raise ValueError("Negative TPM")
    for k in range(2):
        tpm[k, :, :, counts[k] > 1] = np.nan
        author[k, :, counts[k] > 1] = np.nan
    return tpm, author, dict(unknown=unknown, ambiguous=int((counts > 1).sum()),
                            unique_by_rep=(counts == 1).sum(axis=1).tolist())


def agreement(computed, author):
    shared = np.isfinite(computed) & np.isfinite(author)
    if not shared.any():
        raise ValueError("No verifiable paired differences")
    error = float(np.abs(computed[shared] - author[shared]).max())
    if error >= .0001:
        raise ValueError(f"Unverified log₂ subtraction, maximum discrepancy {error}")
    return dict(shared=int(shared.sum()), max_error=error,
                extra=int((np.isfinite(computed) & ~shared).sum()),
                author_only=int((np.isfinite(author) & ~shared).sum()))


def read_efficiency(rows, mapping, n):
    values = np.full((2, 3, n), np.nan)
    delta = np.full((3, n), np.nan)
    counts = np.zeros(n, dtype=int)
    unknown = 0
    for row in rows:
        i = resolve(row[0], mapping)
        if i is None:
            unknown += 1
            continue
        counts[i] += 1
        values[:, :, i] = numeric(row[1:7]).reshape(2, 3)
        delta[:, i] = numeric(row[7:10])
    values[:, :, counts > 1] = np.nan
    delta[:, counts > 1] = np.nan
    return values, delta, dict(unknown=unknown, ambiguous=int((counts > 1).sum()),
                               unique=int((counts == 1).sum()), check=agreement(values[1]-values[0],delta))


def log_ratios(levels):
    logs = np.log2(levels, out=np.full(levels.shape, np.nan), where=levels > 0)
    return logs[:, 1] - logs[:, 0]


def paired(rna, footprint):
    output = {}
    for key, x in [("rna", rna), ("footprint", footprint), ("te", footprint-rna)]:
        output[key+"_by_rep"] = x
        output[key+"_valid"] = np.isfinite(x).all(axis=0)
        output[key] = x.mean(axis=0)
        output[key+"_sd"] = x.std(axis=0, ddof=1)
    return output


def verify_design(path):
    with path.open() as f:
        labels = [r["experiment_title"].split(": ")[-1] for r in csv.DictReader(f, delimiter="\t")]
    expected = [f"{q}_{a}_{t}_min_Rep_{k}" for q in ("mRNA","RFP") for a in ARMS
                for t in MINUTES for k in (1, 2)]
    if sorted(labels) != sorted(expected):
        raise ValueError("Unverified sequencing design")


def load_measurements(book, header, mapping, n):
    strings = ["".join(t.itertext()) for t in etree.fromstring(book.read("xl/sharedStrings.xml"))]
    audit, arrays = {}, {}
    for key, i in [("rna", 1), ("footprint", 2), ("te", 3)]:
        rows = read_rows(book, i, strings)
        for j, labels in enumerate(header[str(i)], 1):
            actual = {f"{chr(65+k)}{j}":v for k,v in enumerate(next(rows)) if v is not None}
            if actual != labels:
                raise ValueError("Header mismatch")
        if i == 3:
            arrays["author_te_values"], arrays["author_te"], audit[key] = read_efficiency(
                rows, mapping, n)
        else:
            tpm, original, qc = read_assay(rows, mapping, n)
            arrays["tpm_"+key], arrays["author_"+key+"_by_rep"] = tpm, original
            audit[key] = dict(**qc, check=agreement(log_ratios(tpm), original))
    arrays.update(paired(log_ratios(arrays["tpm_rna"]), log_ratios(arrays["tpm_footprint"])))
    return arrays, audit


def issue(folder):
    atlas = folder.parent/"2026-12-18-systems-atlas"/"issued"
    files = dict(s5=folder/"private"/"mmc6.xlsx", header=folder/"fields2.json",
                 design=folder/"design.tsv", plan=folder/"plan.md", atlas=atlas/"issued.json",
                 metadata=atlas/"metadata.npz",
                 hgnc=folder.parent/"2026-12-18-systems-cell"/"sources"/"hgnc_complete_set.txt")
    if {k:digest(f) for k,f in files.items()} != PINS:
        raise ValueError("Unregistered input")
    verify_design(files["design"])
    with np.load(files["metadata"], allow_pickle=False) as g:
        genes = g["genes"]
    with files["hgnc"].open() as f:
        mapping = names(csv.DictReader(f, delimiter="\t"), genes)
    with ZipFile(files["s5"]) as book:
        arrays, audit = load_measurements(book, json.loads(files["header"].read_text()),
                                          mapping, len(genes))
    arrays.update(genes=genes, minutes=np.array(MINUTES), arms=np.array(ARMS), replicates=np.array(REPS))
    for k in ("rna", "footprint", "te"):
        audit[k]["valid_by_minute"] = arrays[k+"_valid"].sum(1).tolist()
        audit[k]["complete"] = int(arrays[k+"_valid"].all(0).sum())
        audit[k]["one_replicate"] = int((np.isfinite(arrays[k+"_by_rep"]).sum(0) == 1).sum())
    out = folder/"issued"
    with (out/"prior.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    receipt = dict(study=684, inputs=PINS, code=digest(Path(__file__)), coverage=audit,
                   source="Rothenberg et al. 10.1016/j.isci.2018.11.004 Table S5 only",
                   dose="Article 20 nM, methods 20 ng/mL. Unresolved. No conversion.",
                   minutes=MINUTES, arms=ARMS, replicates=REPS, genes=len(genes),
                   estimand="Log2 positive EGF / matched PBS TPM, no zero minute",
                   files={"prior.npz": digest(out/"prior.npz")})
    with (out/"issued.json").open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    issue(parser.parse_args().folder)
