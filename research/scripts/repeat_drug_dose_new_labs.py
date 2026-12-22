"""Form a frozen prospective central-dose panel for CCLE and Genentech."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_drug_data import hash_number, write_json
from repeat_drug_dose_data import donor_map
from repeat_drug_dose_replication_data import make_inputs

SITES = ("CCLE", "gCSI")


def export(root, folder, site, scale):
    src = folder / "source"
    reg = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    )
    cells = pd.read_csv(src / f"{site}_cells.tsv", sep="\t", dtype=str)
    families = donor_map(reg, cells)
    # The original CCLE annotation includes a Latin-1 no-break space in a brand name.
    drugs = pd.read_csv(
        src / f"{site}_drugs.tsv",
        sep="\t",
        dtype=str,
        usecols=["drugid", "inchikey"],
        encoding="latin-1" if site == "CCLE" else "utf-8",
    )
    drugs = drugs[drugs.inchikey.str.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", na=False)]
    groups = drugs.groupby("drugid").inchikey.agg(set)
    chemicals = {d: next(iter(keys)) for d, keys in groups.items() if len(keys) == 1}
    conc = pd.read_csv(src / f"{site}_concentrations.tsv", sep="\t", index_col=0)
    response = pd.read_csv(src / f"{site}_viability.tsv", sep="\t", index_col=0)
    if not conc.index.equals(response.index):
        raise ValueError("Raw dose/viability order mismatch")
    c = conc.iloc[:, 2:].to_numpy(dtype=float)
    y = response.to_numpy(dtype=float)
    if c.shape != y.shape:
        raise ValueError("Dose/viability shape mismatch")
    n = c.shape[1]
    m = pd.DataFrame(
        {
            "family": np.repeat(conc.cell.map(families), n),
            "drug": np.repeat(conc.drug.map(chemicals), n),
            "dose": c.ravel(),
            "viability": y.ravel() / scale,
        }
    ).dropna()
    m = m[np.isfinite(m.dose) & np.isfinite(m.viability) & m.dose.gt(0)].copy()
    m["dose"] = np.char.mod("%.6g", m.dose.to_numpy()).astype(float)
    m.groupby(["family", "drug", "dose"]).viability.mean().to_csv(
        folder / f"{site}_measured.csv.gz", compression="gzip"
    )


def assemble(folder):
    raw = {s: pd.read_csv(folder / f"{s}_measured.csv.gz") for s in SITES}
    dual = set(raw[SITES[0]].family) & set(raw[SITES[1]].family)
    assigned = {}
    for i, s in enumerate(SITES):
        donors = sorted(
            set(raw[s].family),
            key=lambda f: hash_number("repeat-drug-otherlabs-cap", f),
        )
        is_history = {
            f
            for f in donors
            if hash_number("repeat-drug-otherlabs-history", f) % 100 < 55
        }
        history = set([f for f in donors if f in is_history][:200])
        held = set(
            [
                f
                for f in donors
                if f not in is_history
                and (
                    f not in dual
                    or hash_number("repeat-drug-otherlabs-site", f) % 2 == i
                )
            ][:200]
        )
        assigned[s] = history, held
    make_inputs(folder, raw, assigned, SITES, 30, 20)
    old = set()
    for prev in ("dose_replication", "dose_expansion"):
        with np.load(folder.parent / prev / "inputs.npz") as f:
            old.update(f["family"][~f["training"]])
    with np.load(folder / "inputs.npz") as f:
        report = {}
        for s in SITES:
            held = set(f["family"][(f["site"] == s) & ~f["training"]])
            report[s] = {
                "held": len(held),
                "previously_held_at_Broad_or_Sanger": len(held & old),
                "new_to_those_panels": len(held - old),
            }
        write_json(folder / "patient_overlap.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=[*SITES, "assemble"])
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--viability-scale",
        type=float,
        choices=[1.0, 100.0],
        help="Verified scale of the source viability field",
    )
    a = p.parse_args()
    if a.stage == "assemble":
        assemble(a.folder)
    else:
        if not a.viability_scale:
            p.error("Source viability scale is required")
        export(a.root, a.folder, a.stage, a.viability_scale)
