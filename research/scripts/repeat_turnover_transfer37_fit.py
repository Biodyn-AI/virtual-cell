"""Transfer the frozen lower-input and peptide predictors to additional physical laboratories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_time_control import historical_models, time_bank
from repeat_peptide_turnover_transfer_data import REFERENCE, assemble
from repeat_peptide_turnover_transfer_fit import issue as peptide_issue
from repeat_peptide_turnover_transfer_fit import local_rows
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import prepare
from repeat_turnover_multichemistry_donor import run as donor
from repeat_turnover_multichemistry_fit import issue as lower_issue
from repeat_turnover_sparse_source import save_npz
from repeat_turnover_transfer37_source import PANELS, PROSPECTS


def supported_rows(raw, source):
    genes = source["ids"]
    early = source["early"]
    phys = source["physical"]
    pieces = []
    for i, series in enumerate(phys):
        eligible = genes[np.isfinite(early[:, i])]
        tab = raw[(raw.rep.astype(str) == series) & raw.gene.isin(eligible)].copy()
        tab = (
            tab.groupby(["gene", "sequence"], as_index=False)
            .old.median()
            .rename(columns={"old": "raw"})
        )
        observed = tab.groupby("gene").raw.median().reindex(genes).to_numpy()
        if not np.allclose(observed, early[:, i], equal_nan=True, rtol=0, atol=1e-14):
            raise ValueError(
                "Original peptide does not reconstruct the issued physical gene fraction"
            )
        tab["q6"] = tab.raw
        tab["physical"] = series
        pieces.append(tab)
    return pd.concat(pieces, ignore_index=True)


def features(
    root, site, *, historical_sources=None, peptide_archive=None, peptide_sha=None
):
    p = root / (site + "_local.npz")
    if digest(p) != json.loads(p.with_suffix(".json").read_text())["out_sha256"]:
        raise ValueError("The disjoint calibrator source changed")
    prepare(root, site, historical_sources=historical_sources)
    base = root / "peptide" / "models"
    base.mkdir(exist_ok=True, parents=True)
    ref = root.parent / REFERENCE
    h = ref / "peptide_reference.npz"
    if (
        digest(h)
        != json.loads(h.with_suffix(".json").read_text())["training_targets_sha256"]
    ):
        raise ValueError("Historical peptide source changed")
    with np.load(h) as z:
        prior = {k: z[k] for k in ("gene", "sequence", "old6", "old24")}
    fitted = {}
    for method in ("forest", "boost"):
        path = ref / (method + "_trained.npz")
        if (
            digest(path)
            != json.loads(path.with_suffix(".json").read_text())["predictor_sha256"]
        ):
            raise ValueError("Published historical sequence estimator changed")
        with np.load(path) as f:
            fitted[method] = {k: f[k] for k in f.files if "__" in k}
    if peptide_archive is None:
        project, state = PANELS[site]
        peptide_archive = (
            root.parent / PROSPECTS / project / (state + "_6h_peptides.npz")
        )
        peptide_sha = json.loads((root / "source_registration.json").read_text())[site][
            "peptide_sha256"
        ]
    archive = peptide_archive
    if digest(archive) != peptide_sha:
        raise ValueError("Original six-hour native peptide source differs")
    hist_time = historical_models(h)
    with np.load(archive) as f:
        seq = "canonical" if "canonical" in f.files else "sequence"
        raw = pd.DataFrame(
            {"gene": f["gene"], "sequence": f[seq], "old": f["old"], "rep": f["rep"]}
        )
    path = root / "models" / (site + "_features.npz")
    with np.load(p) as local, np.load(path) as standard:
        y = pd.DataFrame(local["late_cal"]).median(axis=1).to_numpy()
        if np.isfinite(y[~local["anchor"]]).any() or not np.array_equal(
            local["ids"], standard["ids"]
        ):
            raise ValueError("Forbidden late value or unmatched gene axis")
        observations = supported_rows(raw, local)
        values, _ = assemble(
            observations,
            prior,
            fitted,
            local["ids"],
            local["anchor"],
            local["physical"],
            local["condition"],
            local["early"],
            6.0,
            y,
            standard["full"],
        )
    panel = base / (site + "_peptides.npz")
    save_npz(panel, values)
    immutable(
        panel.with_suffix(".json"),
        {
            "matrix_sha256": digest(panel),
            "original_early_peptides": digest(archive),
            "lower_features": digest(path),
            "local": digest(p),
        },
    )
    tr, qu = local_rows(values)
    controls = time_bank(observations, values["ids"], hist_time, tr, qu, y)
    names = sorted(controls)
    out = base / (site + "_time_controls.npz")
    save_npz(
        out,
        {
            "ids": values["ids"][qu],
            "anchors": values["ids"][tr],
            "names": np.array(names),
            "values": np.column_stack([controls[n] for n in names]),
        },
    )
    immutable(
        out.with_suffix(".json"),
        {
            "predictions": digest(out),
            "panel_sha256": digest(panel),
            "historical_source": digest(h),
        },
    )


def issue(root, site, budget, task, weight, host=None):
    if (root / "release.json").exists():
        raise ValueError("Receiving outcomes already released")
    if task == "features":
        features(root, site)
    elif budget == "lower" and task == "donor":
        donor(root, site)
    elif budget == "lower":
        lower_issue(root, site, task, weight)
    else:
        peptide_issue(root / "peptide", site, task, weight, host, source_root=root)
    if (root / "release.json").exists():
        raise ValueError("Outcomes released during inference")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=PANELS)
    cli.add_argument("budget", choices=["lower", "peptide"])
    cli.add_argument("task")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--host")
    args = cli.parse_args()
    issue(args.root, args.site, args.budget, args.task, args.weights, args.host)
