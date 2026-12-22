"""Descriptive cross-laboratory concordance of the actual same-compound responses."""

import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from multitask_drug import match_donors
from dependency_expression_data import assay_sources, matched_experiments, read_curves
from dependency_expression_nci_review import loaded, rank_contrast
from superiority_dependency_bridge_study import folders
from superiority_drug_rank import rankings


def diagnose(root, folder):
    registry, _, _ = folders(root)
    meta = pd.read_csv(registry / "Model.csv", keep_default_na=False, dtype=str)
    all_cells = meta[meta.PatientID.ne("") & meta.ModelType.eq("Cell Line")].assign(
        SangerModelID=lambda x: x.ModelID
    )
    roster = pd.read_table(folder / "roster.tsv")
    features, bank, ids, t = loaded(folder)
    truth = np.load(folder / "held_activity.npz")["activity"]
    path, _ = assay_sources(root)
    with zipfile.ZipFile(path) as a:
        experiments = matched_experiments(a)
        cells = pd.read_table(a.open("v20.meta.per_cell_line.txt")).rename(
            columns={"master_ccl_id": "index_ccl"}
        )
        cells = cells[cells.index_ccl.isin(experiments.master_ccl_id)].assign(
            snp_fp_status="SNP-matched-reference"
        )
        links = match_donors(all_cells, cells, set(all_cells.ModelID)).set_index(
            "ModelID"
        )
        ctrp = roster.model.map(links.index_ccl)
        selected = (
            experiments[experiments.master_ccl_id.isin(ctrp.dropna())]
            .set_index("experiment_id")
            .master_ccl_id
        )
        measured = (
            read_curves(a, selected, features["nci_drugs"])
            .reindex(index=ctrp, columns=features["nci_drugs"])
            .to_numpy()
        )
    common = np.isfinite(measured) & np.isfinite(truth)
    keep = common.any(1)
    ok = common[keep]
    y = np.where(ok, truth[keep], np.nan)
    enriched = {k: v[keep] for k, v in bank.items()}
    enriched["measured_matched_CTRP_AUC"] = -measured[keep]
    rank = rankings(enriched, y, "measured_matched_CTRP_AUC")
    direct = {
        k: rank_contrast(enriched, y, "measured_matched_CTRP_AUC", k)
        for k in ["coupled_expression", rank["best"]]
    }
    cols = (ok.sum(0) >= 8) & (np.nanmax(y, 0) > np.nanmin(y, 0))
    out = dict(
        registered_nci=len(ids),
        both_families=int(keep.sum()),
        both_values=int(ok.sum()),
        columns_with_eight=int(cols.sum()),
        paired_scored_values=int(ok[:, cols].sum()),
        ranking=rank,
        fixed_comparisons=direct,
    )
    (folder / "concordance.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        folder / "matched_ctrp_values.npz",
        nci=truth,
        ctrp=measured,
        ids=ids,
        drugs=features["nci_drugs"],
    )
    print(
        out["both_families"],
        out["both_values"],
        out["columns_with_eight"],
        rank["rank"],
        rank["all_ranks"]["coupled_expression"],
        rank["best"],
        rank["best_rank"],
        rank["ci95"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    diagnose(a.root, a.folder)
