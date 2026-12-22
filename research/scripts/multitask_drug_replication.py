"""Form a genuinely new patient set for CTRPv2.0 to GDSC1 bounded-response transfer."""

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from multitask_drug import checksum, disjoint_chemistry, extract_xlsx, match_donors


def remove_pilot_synonyms(chemistry, pilots):
    fields = [key for key in chemistry.columns if key.endswith("inchikey")]
    pairs = []
    for row in chemistry.fillna("").to_dict("records"):
        blocks = set(re.findall(r"([A-Z]{14})-", ";".join(row[f] for f in fields)))
        broad = {int(x) for x in row["ctrp2_master_cpd_id"].split(";") if x.strip().isdigit()}
        gdsc = {int(x) for x in row["gdsc_drugid"].split(";") if x.strip().isdigit()}
        pairs.append((blocks, broad, gdsc))
    noted = set().union(*(b for b, c, _ in pairs if c & pilots))
    return set().union(*(g for b, _, g in pairs if b & noted))


def prepare(root):
    base = root.parent
    primary_sources = base / "source"
    if not (root / "source/gdsc1.csv.gz").is_file():
        extract_xlsx(root / "source", "gdsc1")
    sanger = pd.read_csv(root / "source/gdsc1.csv.gz")
    meta = pd.read_csv(primary_sources / "model.csv", keep_default_na=False)
    mapping = pd.read_csv(primary_sources / "drug-name-map.csv", dtype=str, keep_default_na=False)
    before = np.load(base / "history.npz")
    held = np.load(base / "held_pilots.npz")
    familiar = set(before["patients"]) | set(held["patients"])
    pilots = before["pilots"]
    ignored, outputs = disjoint_chemistry(mapping, set(sanger.DRUG_ID))
    excluded = remove_pilot_synonyms(mapping, set(pilots))
    with zipfile.ZipFile(root / "source/ctrp20.zip") as archive:
        cells = pd.read_table(archive.open("v20.meta.per_cell_line.txt"))
        exps = pd.read_table(archive.open("v20.meta.per_experiment.txt"))
        assays = pd.read_table(
            archive.open("v20.data.curves_post_qc.txt"),
            usecols=["experiment_id", "master_cpd_id", "area_under_curve"],
        )
    exps = exps[exps.snp_fp_status.eq("SNP-matched-reference")]
    cells = (
        cells[cells.master_ccl_id.isin(exps.master_ccl_id)]
        .rename(columns={"master_ccl_id": "index_ccl"})
        .copy()
    )
    cells["snp_fp_status"] = "SNP-matched-reference"
    lines = match_donors(meta, cells, set(sanger.SANGER_MODEL_ID))
    assays = assays[assays.master_cpd_id.isin(pilots)].merge(
        exps[["experiment_id", "master_ccl_id"]].drop_duplicates(),
        on="experiment_id",
        validate="many_to_one",
    )
    X = (
        assays.pivot_table(
            index="master_ccl_id", columns="master_cpd_id", values="area_under_curve"
        )
        .reindex(index=lines.index_ccl, columns=pilots)
        .to_numpy()
    )
    eligible = np.isfinite(X).sum(axis=1) >= 12
    lines = lines.loc[eligible].reset_index(drop=True)
    X = X[eligible]
    historic = lines.PatientID.isin(familiar).to_numpy()
    tissues = lines.OncotreeLineage.replace("", "Unspecified").to_numpy(str)
    Y = sanger.pivot_table(index="SANGER_MODEL_ID", columns="DRUG_ID", values="AUC").reindex(
        lines.SangerModelID
    )
    historical = Y.iloc[historic]
    coverage = historical.count()
    variability = historical.std()
    ids = sorted(
        (
            d
            for d in Y
            if d in outputs
            and d not in excluded
            and coverage[d] >= 0.8 * len(historical)
            and variability[d] > 0
        ),
        key=lambda d: (-coverage[d], d),
    )
    seen = set()
    needs = []
    for drug in ids:
        if outputs[drug] not in seen:
            needs.append(drug)
            seen.add(outputs[drug])
    targets = np.array(sorted(needs))
    values = Y[targets].to_numpy()
    if (~historic).sum() < 25 or len(targets) < 20:
        raise ValueError(f"Insufficient new people or drugs: {(~historic).sum()} / {len(targets)}")
    patient = lines.PatientID.to_numpy(str)
    models = lines.ModelID.to_numpy(str)
    np.savez_compressed(
        root / "history.npz",
        X=X[historic],
        Y=values[historic],
        patients=patient[historic],
        tissues=tissues[historic],
        models=models[historic],
        targets=targets,
        pilots=pilots,
    )
    np.savez_compressed(
        root / "held_pilots.npz",
        X=X[~historic],
        patients=patient[~historic],
        tissues=tissues[~historic],
        models=models[~historic],
        targets=targets,
        pilots=pilots,
    )
    np.savez_compressed(
        root / "held_outcomes.npz",
        Y=values[~historic],
        patients=patient[~historic],
        targets=targets,
    )
    names = sanger.drop_duplicates("DRUG_ID").set_index("DRUG_ID").DRUG_NAME
    receipt = {
        "historical": int(historic.sum()),
        "held": int((~historic).sum()),
        "excluded_matching_drugs": sorted(excluded & set(sanger.DRUG_ID)),
        "targets": {str(k): str(names[k]) for k in targets},
        "originals": {
            name: checksum(root / "source" / name) for name in ("gdsc1.xlsx", "ctrp20.zip")
        },
    }
    (root / "cohort.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "GDSC1 transfer:",
        int(historic.sum()),
        "history,",
        int((~historic).sum()),
        "new patients,",
        len(targets),
        "drugs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
