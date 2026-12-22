"""Independent, labeled-table audit of the 44 historically unexposed organoid forecasts."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import socket
import zipfile

import numpy as np
import pandas as pd


def unique_values(values):
    s = pd.Index(values)
    return set(s[~s.duplicated(keep=False)])


def row_by_name(path, rows, cols, matrix_key, row_key="ids", gene_key="genes"):
    with np.load(path) as a:
        return (
            pd.DataFrame(a[matrix_key], index=a[row_key], columns=a[gene_key])
            .loc[rows, cols]
            .astype("float64")
        )


def correlation(x, y):
    # Work directly from inner products of observed-centered vectors, independent of scorer API.
    a = np.asarray(x, float)
    b = np.asarray(y, float)
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def paired_metrics(truth, pred, tissues):
    # Drop a missing observation before either its truth or prediction can enter a group mean.
    long = pd.DataFrame({"observed": truth.stack(), "predicted": pred.stack()}).dropna()
    long["tissue"] = long.index.get_level_values(0).map(tissues)
    groups = [long.tissue, long.index.get_level_values(1)]
    residual = long[["observed", "predicted"]] - long.groupby(groups)[
        ["observed", "predicted"]
    ].transform("mean")
    # Document the asymmetric alternative where all forecasts center within a cell type before masking.
    pre = pred - pred.groupby(tissues).transform("mean")
    alt = pre.stack().reindex(long.index)
    return {
        "mae_observation_weighted": float(abs(long.predicted - long.observed).mean()),
        "mae_model_weighted": float(abs(truth - pred).mean(axis=1).mean()),
        "tissue_centered_paired_correlation": correlation(
            residual.observed, residual.predicted
        ),
        "tissue_centered_all_prediction_correlation": correlation(
            residual.observed, alt
        ),
        "n": len(long),
    }


def fingerprint(labels):
    return hashlib.sha256(("\n".join(sorted(labels)) + "\n").encode()).hexdigest()


def main(root, output):
    runs = root / "analyses"
    published = root / "source-archives/organoid-fitness-published"
    raw = root / "source-archives/2026-12-05-broad-nextgen-index"
    forecasts = runs / "2026-12-05-organoid-genome-by-patient"
    trplet = runs / "2026-12-05-organoid-trplet"
    with zipfile.ZipFile(published / "validation.zip") as archive:
        registry = [
            x
            for x in archive.namelist()
            if x.endswith("external_test_registry_blinded.csv")
        ][0]
        donors = pd.read_csv(io.BytesIO(archive.read(registry))).ModelID.tolist()
        exclusion = [
            x
            for x in archive.namelist()
            if x.endswith("sanger_independent_cohort_excluded_14.csv")
        ][0]
        sanger_overlap = set(
            pd.read_csv(io.BytesIO(archive.read(exclusion))).broad_model_id.dropna()
        )
    # The figure illustration ACH-002730 had previously been accessed. The historical line table
    # is the pre-specified TrPLet training exposure reference. All remaining patients here are singletons.
    candidate = set(donors) - sanger_overlap - {"ACH-002730"}
    with np.load(trplet / "train.npz") as train:
        training = set(train["lines"])
    with np.load(trplet / "historical_same_model.npz") as matched:
        previously_measured = set(matched["ids"])
    remaining = sorted(candidate - training)
    assert set(remaining) == candidate - previously_measured
    with np.load(runs / "2026-11-30-organoid-published/bridge.npz") as b:
        assert candidate == set(b["br_ids"])
        assert all(not f for r, f in zip(b["br_ids"], b["br_known"]) if r in remaining)
    assert len(candidate) == 84 and len(remaining) == 44
    with np.load(runs / "2026-11-30-organoid-fitness/org_inputs.npz") as a:
        pilot = set(a["genes"][a["panel"]])
    with np.load(runs / "2026-11-30-organoid-assay/queries.npz") as a:
        historical = set(a["prior"])
    with np.load(runs / "2026-12-05-organoid-deviations/marker_forecast.npz") as a:
        illustration = set(a["genes"])
    with (published / "minipool_chronos_gene_effects.csv").open() as source:
        mini = set(next(csv.reader(source))[1:])
    with np.load(forecasts / "axes.npz") as a:
        gene_labels = list(a["genes"])
        eligible = unique_values(gene_labels) - pilot - historical
        assert eligible == set(a["genes"][a["eligible"]])
        id_axis = list(a["ids"])
        tissues = pd.Series(a["tissues"], index=id_axis).loc[remaining]
    with np.load(raw / "organoid_94_gene_effect.npz") as a:
        gene_effect = pd.DataFrame(
            a["gene_effect"], index=a["model"], columns=a["symbol"]
        )
    common = eligible - mini - illustration
    common &= unique_values(gene_effect.columns)
    for fname in [
        "all_predictions.npz",
        "scrubbed/all_predictions.npz",
        "equal_training_predictions.npz",
        "historical_same_model.npz",
    ]:
        with np.load(trplet / fname) as a:
            common &= unique_values(a["genes"])
    author = pd.read_csv(published / "organoids_vs_2d_gene_dependency_tests_full.csv")
    author[["symbol", "entrez"]] = author.Dependency.str.extract(r"^(.*) \((\d+)\)$")
    auth = author[~author.symbol.duplicated(keep=False)].set_index("symbol")
    with np.load(raw / "control_433_gene_mean.npz") as c:
        control = pd.DataFrame(
            {
                "symbol": c["symbol"],
                "entrez": c["entrez"],
                "mean": c["mean"],
                "n": c["count"],
            }
        )
    common &= set(auth.index[auth.AdherentMean.notna()]) & set(
        control.symbol[control["mean"].notna()]
    )
    complete = set(
        gene_effect.loc[remaining].columns[gene_effect.loc[remaining].count() >= 5]
    )
    common = sorted(common & complete)
    truth = gene_effect.loc[remaining, common]
    scores = {}
    for key in ["centered_patient_mix", "half_centered"]:
        with np.load(forecasts / (key + ".npz")) as a:
            pred = (
                pd.DataFrame(a["fitness"], index=id_axis, columns=gene_labels)
                .loc[remaining, common]
                .astype("float64")
            )
            scores[key] = paired_metrics(truth, pred, tissues)
    canonical = row_by_name(trplet / "all_predictions.npz", remaining, common, "p")
    scores["canonical_trplet"] = paired_metrics(truth, canonical, tissues)
    joined = author.merge(
        control, on="entrez", suffixes=("_paper", "_release"), validate="one_to_one"
    )
    full = joined.loc[(joined.n == 433) & (joined.AdherentN == 433)].dropna(
        subset=["mean", "AdherentMean"]
    )
    delta = full["mean"] - full.AdherentMean
    ccheck = {
        "matched_entrez": len(joined),
        "fully_observed_in_both": len(full),
        "same_symbol_in_full": int((full.symbol_paper == full.symbol_release).sum()),
        "pearson": correlation(full["mean"], full.AdherentMean),
        "mae": float(abs(delta).mean()),
        "median_absolute_error": float(abs(delta).median()),
        "rmse": float(np.sqrt((delta**2).mean())),
        "bias_release_minus_paper": float(delta.mean()),
    }
    out = {
        "runtime": {
            "host": socket.gethostname(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "models": len(remaining),
        "exact_models": remaining,
        "model_digest": fingerprint(remaining),
        "genes": len(common),
        "gene_digest": fingerprint(common),
        "tissue_counts": {k: int(v) for k, v in tissues.value_counts().items()},
        "scores": scores,
        "control_433": ccheck,
    }
    output.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {k: out[k] for k in ["models", "genes", "scores", "control_433"]}, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.root, args.output)
