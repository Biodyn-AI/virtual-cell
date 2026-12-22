"""Form exact-chemical and donor-separated drug-transfer panels without exposing test responses."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

SOURCES = ("CTRPv2", "GDSCv1", "GDSCv2")
PREFIX = {"CTRPv2": "CTRP", "GDSCv1": "GDSC", "GDSCv2": "GDSC"}
RECIPIENTS = ("CCLE", "gCSI")
FIELDS = ("auc", "ec50", "einf", "hs")
RESPONSE = "csa_data/raw_data/y_data/response.tsv"
CHEM = "csa_data/raw_data/x_data/drug_info.tsv"


def hash_number(salt, key):
    return int.from_bytes(
        hashlib.sha256((salt + "/" + str(key)).encode()).digest()[:8], "big"
    )


def exact_drugs(chem, receiving, source):
    def identities(prefix):
        part = chem.loc[chem.DrugID.str.startswith(prefix + ".")]
        return part.groupby("improve_chem_id").canSMILES.agg(
            lambda x: frozenset(x.fillna(""))
        )

    left, right = identities(receiving), identities(source)
    return {
        k
        for k in left.index.intersection(right.index)
        if len(left[k]) == 1 and "" not in left[k] and left[k] == right[k]
    }


def release(folder):
    with zipfile.ZipFile(folder / "source/csa_data.zip") as z:
        ids = pd.read_csv(
            z.open(RESPONSE),
            sep="\t",
            usecols=["source", "improve_sample_id", "improve_chem_id"],
        )
        chem = pd.read_csv(z.open(CHEM), sep="\t")
    return ids, chem


def allowed_values(folder, required):
    """The predicate chooses row and field names before parsing any numbers."""
    rows = []
    with (
        zipfile.ZipFile(folder / "source/csa_data.zip") as z,
        z.open(RESPONSE) as binary,
    ):
        reader = csv.reader(io.TextIOWrapper(binary), delimiter="\t")
        head = next(reader)
        source_i, cell_i, drug_i = map(
            head.index, ["source", "improve_sample_id", "improve_chem_id"]
        )
        indices = {k: head.index(k) for k in FIELDS}
        for row in reader:
            source, cell, drug = row[source_i], row[cell_i], row[drug_i]
            fields = required(source, cell, drug)
            if fields:
                rec = {"source": source, "cell": cell, "drug": drug}
                for f in fields:
                    try:
                        rec[f] = float(row[indices[f]])
                    except ValueError:
                        rec[f] = np.nan
                rows.append(rec)
    return pd.DataFrame(rows)


def registries(root, folder):
    ids, chem = release(folder)
    meta = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    ).set_index("ModelID")
    meta = meta[
        meta.PatientID.ne("")
        & meta.OncotreeLineage.ne("")
        & meta.ModelType.eq("Cell Line")
    ]
    rosters = {}
    drugs = {}
    exact = {}
    for assay in RECIPIENTS:
        matched = {s: exact_drugs(chem, assay, PREFIX[s]) for s in SOURCES}
        eligible = ids[ids.source.eq(assay) & ids.improve_sample_id.isin(meta.index)]
        sites = pd.concat(
            [
                ids[ids.source.eq(s) & ids.improve_chem_id.isin(gs)]
                for s, gs in matched.items()
            ]
        )
        pair = ["improve_sample_id", "improve_chem_id"]
        observed = eligible.merge(sites[pair].drop_duplicates(), on=pair, how="inner")
        support = observed.improve_chem_id.value_counts()
        cols = sorted(support[support >= 40].index)
        # Within a patient, select the exact model with most paired source drugs, breaking ties by identifier.
        counts = observed[
            observed.improve_chem_id.isin(cols)
        ].improve_sample_id.value_counts()
        lines = meta.loc[meta.index.intersection(counts.index)].copy()
        lines["cover"] = counts.loc[lines.index]
        lines = (
            lines.sort_index()
            .sort_values("cover", ascending=False, kind="stable")
            .drop_duplicates("PatientID")
        )
        lines["train"] = lines.PatientID.map(
            lambda p: hash_number("virtual-cell-repeat-drug-role", p) % 100 < 55
        )
        rosters[assay] = lines
        drugs[assay] = cols
        exact[assay] = matched
    overlap = set(rosters["CCLE"].PatientID) & set(rosters["gCSI"].PatientID)
    for i, assay in enumerate(RECIPIENTS):
        lines = rosters[assay]
        choose = lines.PatientID.map(
            lambda p: p not in overlap
            or hash_number("virtual-cell-repeat-drug-site", p) % 2 == i
        )
        rosters[assay] = lines[lines.train | choose].sort_index()
    return rosters, drugs, exact


def matrix(frame, ids, drugs, field):
    return (
        frame.pivot_table(index="cell", columns="drug", values=field, aggfunc="median")
        .reindex(index=ids, columns=drugs)
        .to_numpy(float)
    )


def choose_pilots(y, source):
    # Favor available, variable readouts, then discount redundant signals. Inputs are calibration-only.
    cover = np.isfinite(y).mean(0)
    variability = np.nanquantile(y, 0.8, axis=0) - np.nanquantile(y, 0.2, axis=0)
    base = (
        cover
        * (0.3 + 0.7 * np.isfinite(source[:, :, :, 0]).any(2).mean(0))
        * np.maximum(0.005, variability)
    )
    z = np.nan_to_num(
        (y - np.nanmedian(y, axis=0)) / np.maximum(np.nanstd(y, axis=0), 0.005)
    )
    corr = np.nan_to_num(np.corrcoef(z.T))
    selected = []
    for _ in range(4):
        importance = base.copy()
        if selected:
            importance *= np.maximum(0.1, 1.0 - np.max(abs(corr[:, selected]), axis=1))
            importance[selected] = -1
        selected.append(int(np.argmax(importance)))
    return np.array(selected)


def prepare(root, folder):
    roster, drugs, exact = registries(root, folder)
    out = {}
    for assay, lines in roster.items():
        cells = lines.index.tolist()
        train = lines.train.to_numpy(bool)
        historical = set(lines.index[train])
        all_cells = set(cells)
        cols = drugs[assay]
        wanted = set(cols)

        def permitted(s, c, d):
            if c not in all_cells or d not in wanted:
                return ()
            if s in SOURCES and d in exact[assay][s]:
                return FIELDS
            return ("auc",) if s == assay and c in historical else ()

        raw = allowed_values(folder, permitted)
        cube = np.stack(
            [
                np.stack(
                    [matrix(raw[raw.source.eq(s)], cells, cols, k) for k in FIELDS],
                    axis=-1,
                )
                for s in SOURCES
            ],
            axis=2,
        )
        hist = matrix(raw[raw.source.eq(assay)], cells, cols, "auc")
        use = np.isfinite(hist[train]).sum(0) >= 20
        cube = cube[:, use]
        hist = hist[:, use]
        cols = np.array(cols)[use]
        pilots = choose_pilots(hist[train], cube[train])
        pnames = set(cols[pilots])
        qset = set(lines.index[~train])
        query = allowed_values(
            folder,
            lambda s, c, d: (
                ("auc",) if s == assay and c in qset and d in pnames else ()
            ),
        )
        ypilot = hist[:, pilots].copy()
        ypilot[~train] = matrix(query, cells, cols[pilots], "auc")[~train]
        keep = np.isfinite(ypilot).sum(1) >= 2
        if np.any(np.isfinite(hist[~train])):
            raise ValueError("Held outcome reached training bundle")
        score_mask = np.isfinite(cube[:, :, :, 0]).any(2)
        score_mask[:, pilots] = False
        keep &= score_mask.any(1)
        np.savez_compressed(
            folder / f"{assay}_inputs.npz",
            curves=cube[keep].astype("f4"),
            observed_train=hist[keep].astype("f4"),
            pilot_observed=ypilot[keep].astype("f4"),
            pilot_indices=pilots,
            training=train[keep],
            models=np.array(cells)[keep],
            families=lines.PatientID.to_numpy(str)[keep],
            tissues=lines.OncotreeLineage.to_numpy(str)[keep],
            drug_ids=cols.astype(str),
            score_mask=score_mask[keep],
        )
        out[assay] = dict(
            calibration=int((train & keep).sum()),
            held=int((~train & keep).sum()),
            eligible_chemicals=len(cols),
            pilots=cols[pilots].tolist(),
            eligible_matched_pairs=int(score_mask[~train & keep].sum()),
            tissues=int(lines[~train & keep].OncotreeLineage.nunique()),
            exact_source_chemical_ids={
                s: sorted(set(cols) & g) for s, g in exact[assay].items()
            },
        )
    write_json(folder / "cohort.json", out)
    print(
        {
            k: {
                a: s[a]
                for a in (
                    "calibration",
                    "held",
                    "eligible_chemicals",
                    "eligible_matched_pairs",
                    "pilots",
                )
            }
            for k, s in out.items()
        }
    )


def write_json(path, x):
    path.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    prepare(a.root, a.folder)
