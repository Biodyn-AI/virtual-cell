"""Separate peptide-level time-only challenge to the original F33 nominee, with no sequence features."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_peptide_turnover_transfer_data import REFERENCE, SITES, SOURCE, collapse
from repeat_peptide_turnover_transfer_fit import local_rows, scaled_fit
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from xgboost import XGBRegressor


def apply_physical(observations, genes, models):
    q = observations.q6.to_numpy()
    keys = observations[["gene", "physical"]].copy()
    for name, model in models.items():
        argument = q if name == "isotonic" else q[:, None]
        keys[name] = np.clip(model.predict(argument), 0, 1)
    aggregate = (
        keys.groupby(["gene", "physical"])
        .median()
        .groupby("gene")
        .median()
        .reindex(genes)
    )
    return {name: aggregate[name].to_numpy() for name in models}


def historical_models(history):
    models = {
        "isotonic": IsotonicRegression(out_of_bounds="clip"),
        "affine": LinearRegression(),
        "spline": make_pipeline(
            SplineTransformer(n_knots=14, degree=3, knots="quantile"), Ridge(1)
        ),
        "forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=1
        ),
        "boost": XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
        ),
    }
    historical = json.loads(history.with_suffix(".json").read_text())
    if historical["training_targets_sha256"] != digest(history):
        raise ValueError("Historical source changed")
    with np.load(history) as z:
        q = z["old6"]
        for name, model in models.items():
            model.fit(q if name == "isotonic" else q[:, None], z["old24"])
    return models


def time_bank(observations, genes, models, tr, qu, y):
    ctrl = apply_physical(observations, genes, models)
    bank = {}
    for name, proj in ctrl.items():
        bank[name] = proj[qu]
        bank[name + "/local_affine"] = scaled_fit(
            Ridge(1), proj[tr, None], proj[qu, None], y[tr]
        )
        bank[name + "/local_isotonic"] = (
            IsotonicRegression(out_of_bounds="clip")
            .fit(proj[tr], y[tr])
            .predict(proj[qu])
        )
    return bank


def issue(root):
    original = root.parent / SOURCE
    if (original / "release.json").exists():
        raise ValueError("Original source is open")
    history = root.parent / REFERENCE / "peptide_reference.npz"
    models = historical_models(history)
    folder = root / "historical_time_controls"
    folder.mkdir(exist_ok=True)
    deps = {}
    for site in SITES:
        p = original / (site + "_local.npz")
        with np.load(p) as local:
            genes, anchor, samples, hours, early, late = (
                local[k]
                for k in ("ids", "anchor", "physical", "hours", "early", "late_cal")
            )
        y = pd.DataFrame(late).median(1).to_numpy()
        tr, qu = local_rows({"ids": genes, "anchor": anchor, "y": y})
        physical = []
        for i, sample in enumerate(samples):
            if site == "padova":
                raw = (
                    root.parent
                    / "2026-12-07-repeat-turnover-padova/early"
                    / (sample + ".npz")
                )
            else:
                state = "normal" if site == "colorado" else "differentiate"
                raw = (
                    root.parent
                    / "2026-12-07-repeat-turnover-colorado/early"
                    / state
                    / f"paired_6h_series{i + 1}.npz"
                )
            with np.load(raw) as z:
                arr = collapse(z, set(genes), hours[0])
            native = arr.groupby("gene").raw.median().clip(0, 1).reindex(genes)
            if not np.allclose(native, early[:, i], atol=1e-14, rtol=0, equal_nan=True):
                raise ValueError("Early source reissue differs")
            arr["physical"] = sample
            physical.append(arr)
        bank = time_bank(
            pd.concat(physical, ignore_index=True), genes, models, tr, qu, y
        )
        names = sorted(bank)
        dest = folder / (site + ".npz")
        save_npz(
            dest,
            {
                "ids": genes[qu],
                "anchors": genes[tr],
                "names": np.array(names),
                "values": np.column_stack([bank[n] for n in names]),
            },
        )
        deps[site] = {
            "predictor_sha256": digest(dest),
            "local_sha256": digest(p),
            "held": len(qu),
            "methods": len(names),
        }
    if (original / "release.json").exists():
        raise ValueError("Original source was released during this additional forecast")
    save_json(
        folder / "release.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "holdout_closed": True,
            "sites": deps,
            "reference_sha256": digest(history),
            "code_sha256": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    issue(cli.parse_args().root)
