"""Project permitted physical peptide ratios into the two external perturbation comparisons."""

import argparse
import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.SeqIO.FastaIO import SimpleFastaParser
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_dia import unique_backbones
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

META = [
    "Sequence",
    "Gene names",
    "Proteins",
    "Unique (Groups)",
    "Reverse",
    "Potential contaminant",
]
ARMS = {
    "swiss": ("swiss_memory", "swiss_memory_active"),
    "dundee": ("dundee_vehicle", "dundee_oht"),
}


def sequence_key(row, cols, accessions):
    if (
        row[cols["Reverse"]].strip()
        or row[cols["Potential contaminant"]].strip()
        or row[cols["Unique (Groups)"]].strip().lower() not in ("yes", "+", "1", "true")
    ):
        return None
    sequence = row[cols["Sequence"]].strip().upper()
    if not sequence.isalpha() or not ("R" in sequence or "K" in sequence):
        return None
    genes = {v.strip().upper() for v in row[cols["Gene names"]].split(";") if v.strip()}
    if not genes:
        proteins = {
            p.strip().removeprefix("sp|").split("|")[0].split("-")[0]
            for p in row[cols["Proteins"]].split(";")
            if p.strip()
        }
        genes = {accessions.get(p) for p in proteins}
    return (
        (next(iter(genes)), sequence) if len(genes) == 1 and None not in genes else None
    )


def columns(root, site, hour):
    if site == "swiss":
        notes = json.loads((root / "metadata/swiss_donor_metadata.json").read_text())[
            "qualifying"
        ]
        donors = ["Do108", "Do109", "Do4150", "DoXY"]
        return donors, {
            arm: [
                "Ratio H/L " + notes["Mem/" + d][state + "/" + str(hour)]
                for d in donors
            ]
            for arm, state in zip(ARMS[site], ("Rest", "Act"), strict=True)
        }
    return ["R1", "R2", "R3"], {
        arm: [f"Ratio H/M LMH_{state}_T{hour:02}_R{i}" for i in (1, 2, 3)]
        for arm, state in zip(ARMS[site], ("VEH", "OHT"), strict=True)
    }


def collect(header, rows, requested, membership, accessions, permitted):
    positions = {v: header.index(v) for v in META}
    idx = {a: [header.index(k) for k in cols] for a, cols in requested.items()}
    picks = {a: [] for a in requested}
    for row in rows:
        key = sequence_key(row, positions, accessions)
        if key not in membership:
            continue
        g, s = membership[key]
        for a, channels in idx.items():
            # The gene and role gate precedes every integer access to a late ratio column.
            if permitted[a] is not None and g not in permitted[a]:
                continue
            for j, k in enumerate(channels):
                raw = row[k].strip()
                if not raw:
                    continue
                try:
                    r = float(raw)
                except ValueError:
                    continue
                if np.isfinite(r) and r > 0:
                    picks[a].append((g, s, j, 1 / (1 + r)))
    result = {}
    for a, v in picks.items():
        tab = pd.DataFrame(v, columns=["gene", "sequence", "physical_index", "old"])
        result[a] = tab.groupby(
            ["gene", "sequence", "physical_index"], as_index=False, sort=True
        ).old.median()
    return result


def physical_matrix(frame, ids, physical):
    shape = (len(ids), len(physical))
    values = np.full(shape, np.nan)
    count = np.zeros(shape, int)
    pos = {g: i for i, g in enumerate(ids)}
    for (gene, j), parts in frame.groupby(["gene", "physical_index"]).old:
        i = pos[gene]
        n = len(parts)
        count[i, j] = n
        if n >= 2:
            values[i, j] = np.median(parts)
    return values, count


def annotations(root, site, raw, fasta):
    path = root / "source" / (site + "_backbones.npz")
    fasta_hash = digest(fasta)
    expected = json.loads(fasta.with_name("UP000005640_reviewed.json").read_text())
    if fasta_hash != expected["uncompressed_sha256"]:
        raise ValueError("Reviewed gene reference changed")
    accession = {}
    with fasta.open() as stream:
        for header, _ in SimpleFastaParser(stream):
            gene = re.search(r"\bGN=(\S+)", header)
            key = header.split()[0].split("|")
            if len(key) > 1 and gene:
                accession[key[1]] = gene[1].upper()
    if not path.exists():
        # This pass reads only identity, protein membership and QC for every deposited peptide.
        tab = pd.read_csv(
            raw, sep="\t", usecols=META, dtype=str, keep_default_na=False
        )[META]
        idx = {k: i for i, k in enumerate(META)}
        keys = {
            key
            for row in tab.itertuples(index=False, name=None)
            if (key := sequence_key(row, idx, accession)) is not None
        }
        unique = unique_backbones(sorted(keys), fasta)
        allowed = {(g, s.replace("I", "L")): s for g, s in unique}
        entries = [
            (g, s, allowed[g, s.replace("I", "L")])
            for g, s in sorted(keys)
            if (g, s.replace("I", "L")) in allowed
        ]
        g, s, canonical = zip(*entries, strict=True)
        save_npz(
            path,
            {
                "gene": np.array(g),
                "sequence": np.array(s),
                "canonical": np.array(canonical),
            },
        )
        save_json(
            path.with_suffix(".json"),
            {
                "reference_sha256": fasta_hash,
                "numeric_sha256": digest(path),
                "input_unique_keys": len(keys),
                "supported_keys": len(entries),
            },
        )
    with np.load(path) as a:
        mapping = {
            (g, s): (g, c)
            for g, s, c in zip(a["gene"], a["sequence"], a["canonical"], strict=True)
        }
    return mapping, accession


def read_native(raw, names, mapping, accessions, permits):
    # The Dundee deposit includes peptide annotations exceeding the CSV default.
    previous = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous, raw.stat().st_size))
        with raw.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            return collect(next(reader), reader, names, mapping, accessions, permits)
    finally:
        csv.field_size_limit(previous)


def project(root, site, stage):
    if stage == "truth":
        from repeat_turnover_perturbation_external_score import verify_release

        verify_release(root)
    if stage == "local" and (root / "release.json").exists():
        raise ValueError("Calibration was requested after release")
    raw = root / "source" / (site + "_peptides.txt")
    proof = json.loads((root / "source" / (site + "_peptides_source.json")).read_text())
    if digest(raw) != proof["sha256"]:
        raise ValueError("Signed native peptide source changed")
    fasta = (
        root.parent
        / "2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta"
    )
    mapping, accessions = annotations(root, site, raw, fasta)
    physical, names = columns(root, site, 6 if stage == "early" else 24)
    permits = {a: None for a in names}
    blinds = {}
    for a in names:
        if stage != "early":
            with np.load(root / (a + "_blind.npz")) as z:
                blinds[a] = dict(z)
            mask = blinds[a]["anchor"]
            permits[a] = set(blinds[a]["ids"][mask if stage == "local" else ~mask])
    found = read_native(raw, names, mapping, accessions, permits)
    summary = {}
    for arm, frame in found.items():
        if stage == "early":
            ids = np.array(sorted(set(frame.gene)))
            m, n = physical_matrix(frame, ids, physical)
            good = np.isfinite(m).any(1)
            ids, m, n = ids[good], m[good], n[good]
            arr = {
                "ids": ids,
                "gene": ids,
                "group": ids,
                "physical": np.array(physical),
                "condition": np.full(len(physical), arm),
                "anchor": np.array([role(g) for g in ids]),
                "early": m,
                "peptides": n,
                "early_backbones": n,
                "old_unbounded": m,
                "hours": np.full(len(physical), 6.0),
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                arr["early_rsd"] = np.nanstd(m, 1, ddof=1) / np.nanmean(m, 1)
            dest = root / (arm + "_blind.npz")
            save_npz(dest, arr)
            pep = root / (arm + "_6h_peptides.npz")
            save_npz(
                pep,
                {
                    "gene": frame.gene.to_numpy(str),
                    "sequence": frame.sequence.to_numpy(str),
                    "rep": np.array(physical)[frame.physical_index.to_numpy(int)],
                    "old": frame.old.to_numpy(float),
                },
            )
        else:
            arr = blinds[arm]
            ids = arr["ids"]
            m, n = physical_matrix(frame, ids, physical)
            if np.isfinite(m[[g not in permits[arm] for g in ids]]).any():
                raise ValueError("Late stage disclosed a forbidden protein")
            dest = root / (arm + "_" + stage + ".npz")
            if stage == "local":
                arr["late_cal"] = m
            else:
                arr = {
                    "ids": ids,
                    "gene": ids,
                    "physical": np.array(physical),
                    "condition": arr["condition"],
                    "late": m,
                }
            save_npz(dest, arr)
        details = {
            "out_sha256": digest(dest),
            "source_sha256": proof["sha256"],
            "physical": physical,
            "columns": names[arm],
            "eligible_genes": len(ids),
            "measured_genes": int(np.isfinite(m).any(1).sum()),
            "measured_by_culture": np.isfinite(m).sum(0).tolist(),
            "physical_backbones": len(frame),
        }
        if stage == "early":
            details["peptide_sha256"] = digest(pep)
        summary[arm] = details
        save_json(dest.with_suffix(".json"), details)
    print(
        site,
        stage,
        {a: (d["eligible_genes"], d["measured_genes"]) for a, d in summary.items()},
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=ARMS)
    cli.add_argument("stage", choices=("early", "local", "truth"))
    a = cli.parse_args()
    project(a.root, a.site, a.stage)
