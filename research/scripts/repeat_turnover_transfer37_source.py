"""Restrict each receiving 24-hour study to authorized gene roles before reading measurements."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from repeat_dry_mass_score import immutable
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_dia import unique_backbones
from repeat_turnover_cambridge_source import paired_rows
from repeat_turnover_external_data import digest
from repeat_turnover_nagoya_source import META, paired
from repeat_turnover_sparse_source import save_npz

PANELS = {
    "cambridge": ("PXD051303", "untrt"),
    "cambridge_gc7": ("PXD051303", "GC7"),
    "nagoya": ("JPST004574", "WT"),
    "nagoya_ko": ("JPST004574", "KO"),
}
PROSPECTS = "2026-12-07-repeat-turnover-prospects"
F27 = "2026-12-07-repeat-turnover-multichemistry"
F33 = "2026-12-07-repeat-peptide-turnover-transfer"


def retained(stream, gene_field, columns, permitted):
    """Select string cells by gene and acquisition before any abundance is converted."""
    reader = csv.reader(stream, delimiter="\t")
    header = next(reader)
    if len(set(header)) != len(header) or not set(columns + [gene_field]) <= set(
        header
    ):
        raise ValueError("Unexpected study measurement columns")
    index = header.index(gene_field)
    keep = [header.index(c) for c in columns]
    rows = []
    for row in reader:
        g = row[index].strip().upper()
        if gene_field == "Master Protein Descriptions":
            match = re.search(r"\bGN=(\S+)", g)
            g = match[1] if match else ""
        if g in permitted:
            rows.append([row[k] for k in keep])
    return pd.DataFrame(rows, columns=columns)


def physical_fractions(rows, ids):
    backbone = rows.groupby(["gene", "rep", "sequence"]).old.median()
    measured = backbone.groupby(level=["gene", "rep"])
    return (
        measured.median()
        .where(measured.size() >= 2)
        .unstack()
        .reindex(index=ids, columns=[1, 2, 3])
        .to_numpy()
    )


def early(root):
    root.mkdir(exist_ok=True, parents=True)
    enrollment = {}
    p0 = root.parent / F27
    old = json.loads((p0 / "previous_gene_exposure.json").read_text())
    known = (
        set(old["earlier_turnover_genes"])
        | set(old["colorado_rate_table_or_alias"])
        | set(
            json.loads((p0 / "previous_neuronal_identities.json").read_text())["genes"]
        )
    )
    for s in ("colorado", "padova", "colorado_diff"):
        with np.load(p0 / (s + "_blind.npz")) as original:
            known.update(original["ids"].tolist())
    for site, (project, state) in PANELS.items():
        p = root.parent / PROSPECTS / project
        src = p / (state + "_blind.npz")
        rec = json.loads((p / "six_hour_eligibility.json").read_text())["panels"][state]
        if (
            digest(src) != rec["blind_sha256"]
            or digest(p / (state + "_6h_peptides.npz")) != rec["peptide_sha256"]
        ):
            raise ValueError("Previously enrolled physical source differs")
        with np.load(src) as z:
            arr = {k: z[k] for k in z.files}
        ids = arr["ids"]
        if not np.array_equal(
            arr["anchor"], [role(g) for g in ids]
        ) or not np.array_equal(arr["physical"], ["1", "2", "3"]):
            raise ValueError("Physical or gene roles changed")
        fractions = arr["early"]
        repeated = np.isfinite(fractions).sum(1) > 1
        rsd = np.full(len(ids), np.nan)
        rsd[repeated] = np.nanstd(fractions[repeated], axis=1, ddof=1) / np.nanmean(
            fractions[repeated], axis=1
        )
        arr.update(
            peptides=arr["early_backbones"],
            old_unbounded=fractions,
            early_rsd=rsd,
            novel_to_prior_assays=np.array([g not in known for g in ids]),
        )
        target = root / (site + "_blind.npz")
        save_npz(target, arr)
        enrollment[site] = {
            "physical_source": project,
            "state": state,
            "original_blind_sha256": rec["blind_sha256"],
            "peptide_sha256": rec["peptide_sha256"],
            "blind_sha256": digest(target),
            "eligible": len(ids),
            "held": int((~arr["anchor"]).sum()),
        }
    immutable(root / "source_registration.json", enrollment)


def permitted_genes(root, site, stage):
    if stage == "truth":
        from repeat_turnover_transfer37_score import verify_release

        verify_release(root)
    elif stage == "local":
        from repeat_peptide_turnover_transfer_score import verified
        from repeat_turnover_multichemistry_score import verify_release

        verify_release(root.parent / F27)
        prior = root.parent / F33
        # The second SSD copy was mirrored before the original Colorado/Padova held release.
        signed = prior / "crucial_signed_result"
        if not (signed / "historical_time_controls/joint.json").exists():
            raise ValueError("Earlier peptide forecasts are still being verified")
        verified(signed)
        joint = json.loads((signed / "historical_time_controls/joint.json").read_text())
        if (
            digest(signed / "release.json") != joint["F33_core_sha256"]
            or not joint["holdout_closed"]
        ):
            raise ValueError("Invalid earlier peptide forecast signature")
    else:
        raise ValueError("Unknown source stage")
    registry = json.loads((root / "source_registration.json").read_text())
    p = root / (site + "_blind.npz")
    if digest(p) != registry[site]["blind_sha256"]:
        raise ValueError("Receiving source changed")
    with np.load(p) as z:
        if not np.array_equal(z["anchor"], [role(g) for g in z["ids"]]):
            raise ValueError("Receiving role changed")
        return set(z["ids"][z["anchor"] if stage == "local" else ~z["anchor"]])


def late_cambridge(directory, state, allowed):
    inventory = json.loads((directory / "inventory.json").read_text())
    ref = inventory["sha"]
    hashes = {r["path"]: r["sha"] for r in inventory["tree"]}
    registry = json.loads((directory / "physical_registry.json").read_text())
    source = directory / "sealed_late"
    source.mkdir(exist_ok=True)
    numbers = [3, 9, 15] if state == "untrt" else [6, 12, 18]
    frames = []
    checks = {}
    for rep, i in enumerate(numbers, 1):
        m = registry[str(i)]
        if (m["time"], m["trt"], m["rep"]) != ("24", state, str(rep)):
            raise ValueError("Late Cambridge culture or state differs")
        name = f"Aris_{i}_PeptideGroups.txt"
        p = source / name
        if not p.exists():
            u = f"https://raw.githubusercontent.com/MRCToxBioinformatics/eIF5A_hypusination_inhibition_silac/{ref}/raw/{name}"
            r = requests.get(u, timeout=(12, 120))
            r.raise_for_status()
            if (
                hashlib.sha1(
                    f"blob {len(r.content)}\0".encode() + r.content
                ).hexdigest()
                != hashes["raw/" + name]
            ):
                raise ValueError("Downloaded 24h original differs")
            part = p.with_suffix(".partial")
            part.write_bytes(r.content)
            part.replace(p)
        with p.open("rb") as f:
            h = hashlib.sha1(f"blob {p.stat().st_size}\0".encode())
            for buf in iter(lambda: f.read(2**19), b""):
                h.update(buf)
        if h.hexdigest() != hashes["raw/" + name]:
            raise ValueError("Stored 24h original differs")
        with p.open() as f:
            header = next(csv.reader(f, delimiter="\t"))
            f.seek(0)
            meta = [
                "Sequence",
                "Master Protein Descriptions",
                "Master Protein Accessions",
                "Confidence",
                "PSM Ambiguity",
                "Number of Protein Groups",
                "Qvality q-value",
                "Contaminant",
                "Quan Info",
            ]
            fields = meta + [
                k
                for k in header
                if (k.startswith("Found in Sample in ") and f" F{i} " in k)
                or k in (f"Abundance F{i} Light Sample", f"Abundance F{i} Heavy Sample")
            ]
            row = retained(f, "Master Protein Descriptions", fields, allowed)
        frames.append(paired_rows(row, i).assign(rep=rep))
        checks[name] = digest(p)
    return pd.concat(frames, ignore_index=True), checks


def late_nagoya(directory, state, allowed):
    p = directory / "sealed_matrix/293_pSILAC_report.pr_matrix.tsv"
    expected = json.loads((directory / "precursor_source.json").read_text())
    if digest(p) != expected["sha256"]:
        raise ValueError("Nagoya physical source changed")
    header = (directory / "precursor_header.txt").read_text().strip().split("\t")
    cols = [
        next(k for k in header if k.endswith(f"_{state}_24h_{rep}.raw"))
        for rep in (1, 2, 3)
    ]
    with p.open() as f:
        rows = retained(f, "Genes", META + cols, allowed)
    for k in ["Precursor.Charge", "Proteotypic", *cols]:
        rows[k] = pd.to_numeric(rows[k], errors="coerce")
    projections = paired(rows, cols)
    table = projections.melt(
        id_vars=["gene", "sequence"],
        value_vars=cols,
        var_name="source",
        value_name="old",
    ).dropna(subset="old")
    table["rep"] = table.source.map(dict(zip(cols, [1, 2, 3], strict=True)))
    return table, {"matrix_sha256": expected["sha256"]}


def measure(root, site, stage):
    permitted = permitted_genes(root, site, stage)
    project, state = PANELS[site]
    p = root.parent / PROSPECTS / project
    reader = late_cambridge if project == "PXD051303" else late_nagoya
    raw, checks = reader(p, state, permitted)
    fasta = (
        root.parent
        / "2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta"
    )
    saved = json.loads(fasta.with_suffix(".json").read_text())
    if digest(fasta) != saved["uncompressed_sha256"]:
        raise ValueError("Reference proteome changed")
    keys = list(
        raw[["gene", "sequence"]].drop_duplicates().itertuples(index=False, name=None)
    )
    accepted = pd.DataFrame(unique_backbones(keys, fasta), columns=["gene", "backbone"])
    accepted["isobar"] = accepted.backbone.str.replace("I", "L")
    raw["isobar"] = raw.sequence.str.replace("I", "L")
    clean = raw.merge(
        accepted.drop_duplicates(), on=["gene", "isobar"], validate="many_to_one"
    )
    with np.load(root / (site + "_blind.npz")) as z:
        arr = {k: z[k] for k in z.files}
    clean["sequence"] = clean.backbone
    if not set(clean.gene) <= permitted:
        raise ValueError("Late gene outside permitted role")
    values = physical_fractions(clean, arr["ids"])
    if np.isfinite(values[~np.isin(arr["ids"], list(permitted))]).any():
        raise ValueError("Unexpected unmasked target")
    arr["late_cal" if stage == "local" else "late"] = values
    out = root / (site + "_" + stage + ".npz")
    save_npz(out, arr)
    immutable(
        out.with_suffix(".json"),
        {
            "site": site,
            "stage": stage,
            "out_sha256": digest(out),
            "source_sha256": checks,
            "permitted": len(permitted),
            "measured": int(np.isfinite(values).any(1).sum()),
            "by_physical": np.isfinite(values).sum(0).tolist(),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["early", "local", "truth"])
    cli.add_argument("--site", choices=PANELS)
    args = cli.parse_args()
    if args.stage == "early":
        early(args.root)
    elif args.site:
        measure(args.root, args.site, args.stage)
    else:
        cli.error("Select a receiving site for this physical measurement")
