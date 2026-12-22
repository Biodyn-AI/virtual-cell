"""Fit original GRmetrics R and gr_metrics Python to outcome-masked dose series."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import scipy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(source):
    anchors = pd.read_csv(source / "calibration.csv", float_precision="round_trip")
    targets = pd.read_csv(source / "targets.csv", float_precision="round_trip")
    if set(("gr", "count")) & set(targets):
        raise ValueError("Targets include a response column")
    for frame in (anchors, targets):
        cols = ["site", "repeat", "drug"]
        if "line" in frame and frame.line.nunique() != 1:
            raise ValueError("Expected one receiving cell line")
        if (
            frame[cols].isna().any().any()
            or frame[cols].apply(lambda s: s.str.contains(r"\|")).any().any()
        ):
            raise ValueError("Missing or ambiguous source identities")
        if (
            frame.source_row.duplicated().any()
            or (frame.dose <= 0).any()
            or not np.isfinite(frame.dose).all()
        ):
            raise ValueError("Invalid source row or concentration")
        frame["pooled"] = frame["site"] + "|" + frame["drug"]
        frame["separate"] = frame["pooled"] + "|" + frame["repeat"]
    if set(anchors.source_row) & set(targets.source_row):
        raise ValueError("Overlapping physical roster keys")
    if not np.isfinite(anchors[["gr", "count", "time0", "control"]]).all().all():
        raise ValueError("Calibration includes nonfinite values")
    for group, query in targets.groupby("separate"):
        visible = anchors.loc[anchors.separate == group, "dose"]
        if (
            len(visible) < 3
            or query.dose.isin(visible).any()
            or not query.dose.between(visible.min(), visible.max()).all()
        ):
            raise ValueError(
                "Every query must be hidden between visible calibration doses"
            )
    return anchors, targets


def evaluate(dose, parameters):
    """Flat R predictions use flat_fit_GR, irrespective of the recorded terminal response."""
    flat = parameters["flat"].to_numpy(bool)
    values = parameters["constant"].to_numpy(float).copy()
    hill = parameters.loc[~flat]
    values[~flat] = hill.infimum + (1 - hill.infimum) / (
        1 + (dose[~flat] / hill.midpoint) ** hill.slope
    )
    return values


def upstream_python(stage):
    path = stage / "upstream/gr_metrics/SRC/python/gr50/__init__.py"
    spec = importlib.util.spec_from_file_location("published_gr50", path)
    gr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gr)
    return gr


def python_fits(anchors, upstream):
    fits = []
    measurements = anchors.rename(columns={"dose": "concentration", "gr": "GRvalue"})
    for mode in ("separate", "pooled"):
        for setting, alpha in (("default", 0.05), ("force", 1.0)):
            table = upstream.gr_metrics(measurements, alpha=alpha, keys=[mode])
            for _, row in table.iterrows():
                flat = row.GEC50 == 0
                fits.append(
                    dict(
                        method=f"gr_metrics_python/{mode}/{setting}",
                        mode=mode,
                        key=row[mode],
                        flat=flat,
                        constant=row.GRinf if flat else np.nan,
                        infimum=row.GRinf,
                        midpoint=row.GEC50,
                        slope=row.h_GR,
                        pvalue=row.pval_GR,
                    )
                )
    return pd.DataFrame(fits)


def run(source, stage, r_library):
    anchors, targets = inputs(source)
    anchors.to_csv(stage / "joined_anchor_inputs.csv", index=False)
    r_source = stage / "upstream/Bioc_GRmetrics/R/GRfunctions.R"
    r_parameters = stage / "r_parameters.csv"
    env = {**os.environ, "R_LIBS_USER": str(r_library)}
    subprocess.run(
        [
            "Rscript",
            str(Path(__file__).with_suffix(".R")),
            str(r_source),
            str(stage / "joined_anchor_inputs.csv"),
            str(r_parameters),
        ],
        env=env,
        check=True,
    )
    python = python_fits(anchors, upstream_python(stage))
    fits = pd.concat([pd.read_csv(r_parameters), python], ignore_index=True)
    fits.to_csv(stage / "parameters.csv", index=False)
    names, values, coverage = [], [], {}
    for method, params in fits.groupby("method", sort=True):
        mode = params["mode"].iloc[0]
        if params.key.duplicated().any() or not targets[mode].isin(params.key).all():
            raise ValueError("Forecast keys missing or repeated")
        rows = params.set_index("key").loc[targets[mode]]
        predictions = evaluate(targets.dose.to_numpy(), rows)
        names.append(method)
        values.append(predictions)
        coverage[method] = {
            "curves": len(params),
            "flat_curves": int(params.flat.sum()),
            "finite_queries": int(np.isfinite(predictions).sum()),
            "finite_pvalues": int(np.isfinite(params.pvalue).sum()),
        }
    bank = stage / "forecasts.npz"
    np.savez_compressed(
        bank,
        ids=targets.source_row.to_numpy(int),
        names=np.array(names),
        values=np.array(values).T,
    )
    versions = subprocess.check_output(
        [
            "Rscript",
            "-e",
            'cat(R.version.string, "drc",as.character(packageVersion("drc")))',
        ],
        env=env,
        text=True,
    )
    receipt = {
        "methods": coverage,
        "by_center": targets.site.value_counts().to_dict(),
        "anchors": len(anchors),
        "queries": len(targets),
        "input_sha256": {
            n: sha(source / n) for n in ("calibration.csv", "targets.csv")
        },
        "upstream": {
            str(p.relative_to(stage)): sha(p)
            for p in (
                r_source,
                stage / "upstream/gr_metrics/SRC/python/gr50/__init__.py",
            )
        },
        "parameters_sha256": sha(stage / "parameters.csv"),
        "bank_sha256": sha(bank),
        "R": versions,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }
    (stage / "coverage.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {"queries": len(targets), "methods": len(names), "bank_sha256": sha(bank)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("r_library", type=Path)
    args = parser.parse_args()
    run(args.source, args.stage, args.r_library)
