"""Project authorized time points from three raw studies and seal forecasts before release."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from lxml import etree

SITES = ("dalian", "munich")
SHEETS = {"munich": "41467_2021_27639_MOESM4_ESM.xlsx", "neurons": "mmc10.xlsx"}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def gene_name(raw):
    tokens = {x.strip().upper() for x in re.split("[;,]", str(raw or "")) if x.strip()}
    return tokens.pop() if len(tokens) == 1 else ""


def anchor_for(group):
    digest = hashlib.sha256(("vhcell-turnover-f10/" + group).encode()).digest()
    return int.from_bytes(digest, "big") % 4 == 0


def number(raw):
    try:
        x = float(raw)
        return x if np.isfinite(x) else np.nan
    except (ValueError, TypeError):
        return np.nan


def fraction(raw):
    x = number(raw)
    return x if 0 <= x <= 1 else np.nan


def old_ratio(raw):
    x = number(raw)
    return 1 / (1 + x) if x >= 0 else np.nan


def merge_dishes(stored, incoming):
    incoming = np.asarray(incoming)
    both = np.isfinite(stored) & np.isfinite(incoming)
    if not np.allclose(stored[both], incoming[both], rtol=1e-8, atol=1e-10):
        return False
    fill = np.isnan(stored)
    stored[fill] = incoming[fill]
    return True


def xml_rows(path, sheet, fixed, measure, end_header, allow):
    """Decode measured cells only after the row identifier passes the stage's gate."""
    with zipfile.ZipFile(path) as book:
        sheets = etree.fromstring(book.read("xl/workbook.xml")).find(NS + "sheets")
        rel = next(x.get(REL) for x in sheets if x.get("name") == sheet)
        rels = etree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        target = next(x.get("Target") for x in rels if x.get("Id") == rel)
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            with book.open("xl/sharedStrings.xml") as source:
                for _, item in etree.iterparse(source, events=("end",), tag=NS + "si"):
                    strings.append("".join(item.itertext()))
                    item.clear()
                    while item.getprevious() is not None:
                        del item.getparent()[0]

        def decode(c):
            v = c.findtext(NS + "v")
            if c.get("t") == "s":
                return strings[int(v)]
            if c.get("t") == "inlineStr":
                return "".join(c.itertext())
            return v

        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        wanted = set(fixed) | set(measure)
        with book.open(target) as source:
            for _, row in etree.iterparse(source, events=("end",), tag=NS + "row"):
                if int(row.get("r")) > end_header:
                    cells = {}
                    for c in row.iterchildren(NS + "c"):
                        col = c.get("r").rstrip("0123456789")
                        if col in wanted:
                            cells[col] = c
                    metadata = [decode(cells[k]) if k in cells else None for k in fixed]
                    if allow(metadata):
                        yield metadata, [
                            decode(cells[k]) if k in cells else None for k in measure
                        ]
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]


def refseq_map(root):
    symbols = defaultdict(set)
    with gzip.open(root / "source/human_GRC38p14_features.txt.gz", "rt") as handle:
        for record in csv.DictReader(handle, delimiter="\t"):
            if (
                record["# feature"] == "CDS"
                and record["symbol"]
                and record["product_accession"]
            ):
                symbols[record["product_accession"].split(".")[0]].add(
                    record["symbol"].upper()
                )
    return {k: next(iter(v)) for k, v in symbols.items() if len(v) == 1}


def neurons(root):
    merged = defaultdict(list)
    for (raw,), values in xml_rows(
        root / "source" / SHEETS["neurons"],
        "S2-2",
        ["C"],
        ["J", "K", "L", "M", "N", "O"],
        3,
        lambda _: True,
    ):
        gene = gene_name(raw)
        if gene:
            merged[gene].append(1 - np.array([fraction(x) for x in values]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fractions = np.stack([np.nanmedian(merged[k], axis=0) for k in sorted(merged)])
    keep = np.isfinite(fractions[:, :3]).any(1) & np.isfinite(fractions[:, 3:]).any(1)
    np.savez_compressed(
        root / "neurons.npz",
        gene=np.array(sorted(merged))[keep],
        early=fractions[keep, :3],
        late=fractions[keep, 3:],
    )


def study(root, site, stage, allow):
    """Return id -> (gene, up to four dishes, technical CV), plus exclusion counts."""
    early = stage == "blind"
    records = {}
    excluded = set()
    missing_ids = set()
    if site == "dalian":
        import xlrd

        symbols = refseq_map(root)
        sheet = xlrd.open_workbook(
            root / "source/srep01827-s2.xls", on_demand=True
        ).sheet_by_name("S4-Protein")
        for r in range(1, sheet.nrows):
            acc = re.search(r"\|(?:ref)\|([^|]+)\|", str(sheet.cell_value(r, 0)))
            if not acc:
                missing_ids.add(r)
                continue
            key = acc.group(1)
            if not allow(key):
                continue
            gene = symbols.get(key.split(".")[0], "")
            values = [
                fraction(sheet.cell_value(r, 5 if early else 9)),
                np.nan,
                np.nan,
                np.nan,
            ]
            if key in records:
                if not merge_dishes(records[key][1], values):
                    excluded.add(key)
            else:
                records[key] = (
                    gene,
                    np.array(values),
                    number(sheet.cell_value(r, 6)) if early else np.nan,
                )
    else:
        columns = ["V", "W", "X", "Y"] if early else ["Z", "AA", "AB", "AC"]
        for (symbol, accession, group_id), values in xml_rows(
            root / "source" / SHEETS[site],
            "pSILAC",
            ["C", "B", "E"],
            columns,
            2,
            lambda m: m[2] is not None and allow(str(m[2])),
        ):
            key = str(group_id)
            gene = gene_name(symbol)
            if not gene or ";" in key or "," in key:
                excluded.add(key)
                continue
            dishes = np.array([old_ratio(x) for x in values])
            if key in records:
                if records[key][0] != gene or not merge_dishes(records[key][1], dishes):
                    excluded.add(key)
            else:
                records[key] = (gene, dishes, np.nan)
        for key, (gene, dishes, _) in list(records.items()):
            val = dishes[np.isfinite(dishes)]
            cv = (
                np.std(val, ddof=1) / val.mean()
                if len(val) > 1 and val.mean() > 0
                else np.nan
            )
            records[key] = (gene, dishes, cv)
    return {k: v for k, v in records.items() if k not in excluded}, {
        "ambiguous_or_inconsistent_groups": len(excluded),
        "unparsed_reference_rows": len(missing_ids),
    }


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_banks(root, budget):
    seal = {}
    for site in SITES:
        frame = np.load(root / f"{site}_blind.npz")
        held = frame["ids"][~frame["anchor"]]
        for kind in ("project", "controls"):
            path = root / kind / f"{site}_{budget}.npz"
            with np.load(path) as bank:
                assert len(np.unique(bank["ids"])) == len(held) and set(
                    bank["ids"]
                ) == set(held)
                assert bank["values"].shape == (len(held), len(bank["names"]))
                assert len(bank["names"]) == len(set(bank["names"]))
                assert (
                    np.isfinite(bank["values"]).all()
                    and ((0 <= bank["values"]) & (bank["values"] <= 1)).all()
                )
                assert set(bank["anchors"]) <= set(frame["ids"][frame["anchor"]])
                if budget == "primary":
                    assert len(bank["anchors"]) == 0
            seal[str(path.relative_to(root))] = digest(path)
        for path in (root / "neurons.npz", root / f"{site}_blind.npz"):
            seal[path.name] = digest(path)
        if budget == "secondary":
            path = root / f"{site}_local.npz"
            seal[path.name] = digest(path)
    path = root / f"{budget}_seal.json"
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError(f"{budget} forecast or input changed after sealing")
    path.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")


def prepare(root, stage):
    if any((root / f"{site}_{stage}.npz").exists() for site in SITES):
        raise FileExistsError(
            "Use a fresh destination to reproduce a completed projection"
        )
    if stage == "blind":
        for artifact in json.loads((root / "source/workbooks.json").read_text()):
            if (root / "source" / artifact["file"]).name in [
                *SHEETS.values(),
                "srep01827-s2.xls",
            ]:
                assert digest(root / "source" / artifact["file"]) == artifact["sha256"]
        neurons(root)
    else:
        validate_banks(root, "primary")
        if stage == "truth":
            validate_banks(root, "secondary")
    audit = {}
    for site in SITES:
        if stage == "blind":
            records, audit[site] = study(root, site, stage, lambda _: True)
            ids = sorted(
                key
                for key, (_, early, _) in records.items()
                if np.isfinite(early).any()
            )
            gene = np.array([records[k][0] for k in ids])
            group = np.array([g or k.split(".")[0] for k, g in zip(ids, gene)])
            frame = dict(
                ids=np.array(ids),
                gene=gene,
                group=group,
                anchor=np.array([anchor_for(k) for k in group]),
                early=np.stack([records[k][1] for k in ids]),
                early_rsd=np.array([records[k][2] for k in ids]),
            )
        else:
            with np.load(root / f"{site}_blind.npz") as cached:
                frame = dict(cached)
            approved = set(
                frame["ids"][frame["anchor"] if stage == "local" else ~frame["anchor"]]
            )
            records, audit[site] = study(root, site, stage, approved.__contains__)
            matrix = np.stack(
                [
                    records[k][1] if k in records else np.full(4, np.nan)
                    for k in frame["ids"]
                ]
            )
            if stage == "local":
                frame["late_cal"] = matrix
            else:
                frame = {"ids": frame["ids"], "late": matrix}
            audit[site]["observed_late"] = int(np.isfinite(matrix).any(1).sum())
        np.savez_compressed(root / f"{site}_{stage}.npz", **frame)
        audit[site]["rows"] = len(frame["ids"])
    (root / f"{stage}_projection.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["blind", "local", "truth"])
    args = p.parse_args()
    prepare(args.root, args.stage)
