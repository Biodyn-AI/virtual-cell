"""Form a strictly row-gated external protein-turnover panel from original raw ratios."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SITES = ("swiss", "dundee")
SWISS = {
    "Do108": (
        "180327_MB009_Don108_Resting_6h_N_SILAC",
        "180327_MB009_Don108_Resting_24h_N_SILAC",
    ),
    "Do109": (
        "180327_MB009_Don109_Resting_6h_N_SILAC",
        "180327_MB009_Don109_Resting_48h_N_SILAC",
    ),
    "Do4150": (
        "180604_MB009_Don4150_Resting6h_N_Silac",
        "180611_MB009_Don4150_Resting24h_N_Silac",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def role(gene):
    return (
        int.from_bytes(
            hashlib.sha256(("vhcell-turnover-f14/" + gene).encode()).digest(), "big"
        )
        % 4
        == 0
    )


def collect(header, rows, requested, permitted):
    gene_col = header.index("Gene names")
    qc = [
        header.index(c)
        for c in ("Only identified by site", "Reverse", "Potential contaminant")
    ]
    columns = [header.index(c) for c in requested]
    groups = defaultdict(list)
    counts = defaultdict(int)
    for row in rows:
        counts["deposited_rows"] += 1
        if any(row[i].strip() for i in qc):
            counts["qc_excluded"] += 1
            continue
        labels = {g.strip().upper() for g in row[gene_col].split(";") if g.strip()}
        if len(labels) != 1:
            counts["missing_or_ambiguous_genes"] += 1
            continue
        gene = next(iter(labels))
        if permitted is not None and gene not in permitted:
            continue
        # The role gate must precede every read of a local or held 24-hour field.
        values = []
        for i in columns:
            try:
                ratio = float(row[i])
            except (TypeError, ValueError):
                ratio = np.nan
            values.append(
                1 / (1 + ratio) if np.isfinite(ratio) and ratio > 0 else np.nan
            )
        if np.isfinite(values).any():
            groups[gene].append(values)
    observed = {}
    for gene, values in groups.items():
        array = np.array(values)
        observed[gene] = np.array(
            [
                np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan
                for col in array.T
            ]
        )
    counts["measured_genes"] = len(observed)
    counts["duplicate_measured_group_rows"] = sum(
        len(records) - 1 for records in groups.values()
    )
    return observed, dict(counts)


def fields(site, t):
    if site == "swiss":
        return list(SWISS), ["Ratio H/L " + v[t == 24] for v in SWISS.values()]
    return ["R1", "R2", "R3"], [f"Ratio H/M LMH_VEH_T{t:02}_R{i}" for i in (1, 2, 3)]


def verify_release(root):
    receipt = json.loads((root / "release.json").read_text())["sha256"]
    required = {"nomination.json", "features/complexes.json"}
    for site in SITES:
        required.update((f"{site}_blind.npz", f"{site}_local.npz"))
        required.update(
            f"{bank}/{site}.npz"
            for bank in ("features", "controls", "project", "forecasts")
        )
    if missing := required - receipt.keys():
        raise ValueError(f"Incomplete outcome release receipt: {sorted(missing)}")
    for path, sha in receipt.items():
        if digest(root / path) != sha:
            raise ValueError(f"Sealed object changed: {path}")


def project(root, stage):
    if stage == "truth":
        verify_release(root)
    audit = {}
    for site in SITES:
        physical, requested = fields(site, 6 if stage == "blind" else 24)
        raw = root / "source" / f"{site}_proteinGroups.txt"
        check = json.loads((root / "source" / f"{site}_verified.json").read_text())
        if digest(raw) != check["sha256"]:
            raise ValueError("Source file changed")
        if stage == "blind":
            permitted = None
        else:
            with np.load(root / f"{site}_blind.npz") as original:
                frame = dict(original)
            permitted = set(
                frame["ids"][frame["anchor"] if stage == "local" else ~frame["anchor"]]
            )
        csv.field_size_limit(32 * 1024**2)
        with raw.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            measured, stats = collect(next(reader), reader, requested, permitted)
        if stage == "blind":
            ids = np.array(sorted(measured))
            frame = {
                "ids": ids,
                "gene": ids,
                "group": ids,
                "anchor": np.array([role(g) for g in ids]),
                "physical": np.array(physical + [""]),
            }
        matrix = np.full((len(frame["ids"]), 4), np.nan)
        for i, g in enumerate(frame["ids"]):
            if g in measured:
                matrix[i, : len(physical)] = measured[g]
        if stage == "blind":
            frame["early"] = matrix
            many = np.isfinite(matrix).sum(1) > 1
            frame["early_rsd"] = np.full(len(matrix), np.nan)
            frame["early_rsd"][many] = np.nanstd(matrix[many], 1, ddof=1) / np.nanmean(
                matrix[many], 1
            )
        elif stage == "local":
            frame["late_cal"] = matrix
            if np.isfinite(matrix[~frame["anchor"]]).any():
                raise ValueError("Unexpected query 24-hour value")
        else:
            frame = {"ids": frame["ids"], "physical": frame["physical"], "late": matrix}
        path = root / f"{site}_{stage}.npz"
        with path.with_suffix(".partial").open("wb") as target:
            np.savez_compressed(target, **frame)
        path.with_suffix(".partial").replace(path)
        stats.update(
            physical=physical,
            source_sha256=check["sha256"],
            channels=requested,
            output_sha256=digest(path),
            issued=len(matrix),
            measured=int(np.isfinite(matrix).any(1).sum()),
            per_physical=np.isfinite(matrix).sum(0).tolist(),
        )
        if stage != "truth":
            stats["held_roster"] = int((~frame["anchor"]).sum())
            stats["calibration_roster"] = int(frame["anchor"].sum())
        audit[site] = stats
        print(
            site,
            stage,
            stats["issued"],
            stats["measured"],
            stats.get("held_roster"),
            flush=True,
        )
    (root / f"{stage}_projection.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["blind", "local", "truth"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    project(a.root, a.stage)
