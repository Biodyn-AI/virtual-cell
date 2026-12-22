"""Form fresh assay-specific cohorts without putting held outcomes in the fitting inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from multitask_drug import checksum, match_donors


def pilot_data(reference):
    stored = np.load(reference / "history.npz")
    pilots = stored["pilots"]
    with zipfile.ZipFile(reference / "replication/source/ctrp20.zip") as archive:
        cells = pd.read_table(archive.open("v20.meta.per_cell_line.txt"))
        exps = pd.read_table(archive.open("v20.meta.per_experiment.txt"))
        assays = pd.read_table(
            archive.open("v20.data.curves_post_qc.txt"),
            usecols=["master_cpd_id", "experiment_id", "area_under_curve"],
        )
    exps = exps[exps.snp_fp_status.eq("SNP-matched-reference")]
    cells = (
        cells[cells.master_ccl_id.isin(exps.master_ccl_id)]
        .rename(columns={"master_ccl_id": "index_ccl"})
        .copy()
    )
    cells["snp_fp_status"] = "SNP-matched-reference"
    assays = assays[assays.master_cpd_id.isin(pilots)].merge(
        exps[["experiment_id", "master_ccl_id"]].drop_duplicates(),
        on="experiment_id",
        validate="many_to_one",
    )
    panel = assays.pivot_table(
        index="master_ccl_id", columns="master_cpd_id", values="area_under_curve"
    ).reindex(columns=pilots)
    return cells, panel


def disjoint_prism(mapping, pilot_ids):
    key_columns = [c for c in mapping if c.endswith("inchikey")]
    banned = set()
    registry = {}
    alternatives = {}
    for entry in mapping.to_dict("records"):
        block = entry["inchikey"].split("-")[0]
        if not re.fullmatch("[A-Z]{14}", block):
            continue
        keys = set(
            re.findall(r"([A-Z]{14})-", ";".join(entry[c] for c in key_columns))
        ) | {block}
        if set(entry["ctrp2_master_cpd_id"].split(";")) & set(map(str, pilot_ids)):
            banned.update(keys)
        for code in entry["prism_broad_id"].split(";"):
            if code:
                registry.setdefault(code, set()).add(block)
                alternatives.setdefault(code, set()).update(keys)
    return {
        code: next(iter(blocks))
        for code, blocks in registry.items()
        if len(blocks) == 1 and not alternatives[code] & banned
    }


def source_matrix(reference, folder, assay, models, targets=None):
    if assay == "gdsc2":
        table = pd.read_csv(reference / "source/gdsc2.csv.gz")
        filtered = table[table.SANGER_MODEL_ID.isin(models)]
        matrix = filtered.pivot_table(
            index="SANGER_MODEL_ID", columns="DRUG_ID", values="AUC"
        )
    else:
        source = folder / "source/secondary-screen-dose-response-curve-parameters.csv"
        wanted = set(models)
        chunks = []
        for batch in pd.read_csv(
            source,
            usecols=["broad_id", "depmap_id", "auc", "passed_str_profiling"],
            chunksize=100000,
        ):
            chunks.append(
                batch.loc[
                    batch.depmap_id.isin(wanted) & batch.passed_str_profiling
                ].copy()
            )
        table = pd.concat(chunks)
        mapping = json.loads((folder / "prism_chemicals.json").read_text())
        table["chemical"] = table.broad_id.map(mapping)
        matrix = table.pivot_table(index="depmap_id", columns="chemical", values="auc")
    return matrix.reindex(
        index=models, columns=targets if targets is not None else matrix.columns
    )


def prepare(reference, root):
    meta = pd.read_csv(reference / "source/model.csv", keep_default_na=False)
    mapping = pd.read_csv(
        reference / "source/drug-name-map.csv", dtype=str, keep_default_na=False
    )
    cells, pilot = pilot_data(reference)
    familiar = np.r_[
        np.load(reference / "history.npz")["patients"],
        np.load(reference / "held_pilots.npz")["patients"],
    ]
    gdsc1_seen = np.load(reference / "replication/held_pilots.npz")["patients"]
    chem = disjoint_prism(mapping, pilot.columns)
    (root / "prism_chemicals.json").write_text(json.dumps(chem, sort_keys=True) + "\n")
    for assay in ("gdsc2", "prism"):
        folder = root / assay
        folder.mkdir(exist_ok=True)
        if assay == "gdsc2":
            available = set(
                pd.read_csv(
                    reference / "source/gdsc2.csv.gz", usecols=["SANGER_MODEL_ID"]
                ).SANGER_MODEL_ID
            )
            lines = match_donors(meta, cells, available)
            source_id = "SangerModelID"
        else:
            ids = pd.read_csv(root / "source/secondary-screen-cell-line-info.csv")
            available = set(ids.loc[ids.passed_str_profiling.eq(True), "depmap_id"])
            # This assay identifies lines directly by ACH ID; preserve the verified alias matching.
            direct = meta.assign(SangerModelID=meta.ModelID)
            lines = match_donors(direct, cells, available)
            source_id = "ModelID"
        x = pilot.reindex(lines.index_ccl).to_numpy()
        keep = np.isfinite(x).sum(axis=1) >= 12
        lines = lines.loc[keep].reset_index(drop=True)
        x = x[keep]
        subjects = lines.PatientID.to_numpy(str)
        if len(set(subjects)) != len(subjects):
            raise ValueError("A patient has duplicate rows")
        if assay == "gdsc2":
            partition = np.where(np.isin(subjects, familiar), "history", "test")
        else:
            order = sorted(
                range(len(subjects)),
                key=lambda i: hashlib.sha256(
                    ("drug-prism-v1" + subjects[i]).encode()
                ).digest(),
            )
            partition = np.full(len(subjects), "reserve", dtype="U8")
            partition[order[: int(0.65 * len(order))]] = "history"
            partition[order[int(0.65 * len(order)) : int(0.85 * len(order))]] = "test"
        mask = partition == "history"
        roster = lines[
            ["PatientID", "ModelID", "OncotreeLineage", "SangerModelID"]
        ].copy()
        roster["source_id"] = lines[source_id]
        roster["split"] = partition
        roster["past_gdsc2_donor"] = np.isin(subjects, familiar)
        roster["past_gdsc1_donor"] = np.isin(subjects, np.r_[familiar, gdsc1_seen])
        roster.to_csv(folder / "roster.tsv", sep="\t", index=False)
        fixed = (
            np.load(reference / "history.npz")["targets"] if assay == "gdsc2" else None
        )
        y = source_matrix(
            reference, root, assay, roster.source_id[mask].tolist(), fixed
        )
        if assay == "prism":
            y = y.loc[:, (y.count() >= 0.75 * len(y)) & (y.std() > 1e-8)]
        labels = np.array(y.columns, dtype=int if assay == "gdsc2" else str)
        for name in sorted(set(partition)):
            chosen = partition == name
            contents = dict(
                X=x[chosen],
                patients=subjects[chosen],
                tissues=lines.OncotreeLineage.replace("", "Unspecified").to_numpy(str)[
                    chosen
                ],
                models=lines.ModelID.to_numpy(str)[chosen],
                assay_ids=lines[source_id].to_numpy(str)[chosen],
                pilots=np.asarray(pilot.columns),
                targets=labels,
            )
            if name == "history":
                contents["Y"] = y.to_numpy()
            np.savez_compressed(folder / (name + ".npz"), **contents)
        print(
            assay,
            {k: int(sum(partition == k)) for k in set(partition)},
            "targets",
            len(labels),
            flush=True,
        )
    records = {
        str(f.relative_to(root)): checksum(f)
        for f in (root / "source").glob("*")
        if f.is_file()
    }
    for f in [
        reference / "source/gdsc2.csv.gz",
        reference / "source/gdsc2.xlsx",
        reference / "source/drug-name-map.csv",
        reference / "source/model.csv",
        reference / "replication/source/ctrp20.zip",
    ]:
        records[str(f)] = checksum(f)
    (root / "source_checksums.json").write_text(json.dumps(records, indent=2) + "\n")


def reveal(reference, root, assay, partition):
    folder = root / assay
    with np.load(folder / (partition + ".npz")) as q:
        if not (folder / (partition + "_seal.json")).is_file():
            raise ValueError("A frozen prediction receipt is required")
        frame = source_matrix(
            reference, root, assay, q["assay_ids"].tolist(), q["targets"]
        )
        np.savez_compressed(
            folder / (partition + "_truth.npz"),
            Y=frame.to_numpy(),
            patients=q["patients"],
            targets=q["targets"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "reveal"))
    p.add_argument("reference", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--assay", choices=("prism", "gdsc2"))
    p.add_argument("--partition", default="test")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.reference, args.root)
    else:
        reveal(args.reference, args.root, args.assay, args.partition)
