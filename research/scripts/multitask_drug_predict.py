"""Export or use a labeled CTRP landmark predictor of GDSC drug AUC."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

from vhcell.landmark_transfer import LandmarkTransfer, fit_landmark_transfer
from multitask_drug import checksum, correct_offset, historical_inputs, historical_logit_offset


def export(root):
    h = np.load(root / "history.npz")
    out = root / "portable"
    out.mkdir(exist_ok=True)
    model = LandmarkTransfer.load(root / "shared_model.npz")
    model.save(out / "shared.npz")
    X, _ = historical_inputs(h["X"], h["X"])
    median = np.nanmedian(h["X"], axis=0)
    scale = np.nanstd(h["X"], axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    slope = np.empty((X.shape[1], h["Y"].shape[1]))
    intercept = np.empty(h["Y"].shape[1])
    for j in range(len(intercept)):
        observed = np.isfinite(h["Y"][:, j])
        train = X[observed]
        center = train.mean(axis=0)
        train = train - center
        label = special.logit(np.clip(h["Y"][observed, j], 1e-4, 1 - 1e-4))
        slope[:, j] = np.linalg.solve(
            train.T @ train + np.eye(X.shape[1]) * 96.0, train.T @ (label - label.mean())
        )
        intercept[j] = label.mean() - center @ slope[:, j]
    params = {
        "slope": slope,
        "intercept": intercept,
        "center": median,
        "scale": scale,
        "pilots": h["pilots"],
        "targets": h["targets"],
    }
    seal = json.loads((root / "forecast_seal.json").read_text())
    if "bounded_weights" in seal:
        logit_y = special.logit(np.clip(h["Y"], 1e-4, 1 - 1e-4))
        fit_landmark_transfer(h["X"], logit_y, h["patients"]).save(out / "shared_logit.npz")
        oof = np.load(root / "history_predictions.npz")
        for component in ("logit_96", "shared_logit"):
            params[component + "_offset"] = historical_logit_offset(h["Y"], oof[component])
        params["weights"] = np.array(seal["bounded_weights"])
    np.savez_compressed(out / "linear.npz", **params)
    x = np.load(root / "held_pilots.npz")
    frozen = np.load(root / "predictions.npz")
    reconstructed = predict(out, x["X"])
    discrepancies = {
        n: float(np.max(np.abs(frozen[n] - pred))) for n, pred in reconstructed.items()
    }
    if max(discrepancies.values()) > 1e-10:
        raise ValueError(f"Portable predictor differs from sealed forecasts: {discrepancies}")
    receipt = {
        "patients": len(x["patients"]),
        "predictions_per_method": int(reconstructed["logit_96"].size),
        "max_abs_error_by_method": discrepancies,
        "sha256": {p.name: checksum(p) for p in out.glob("*.npz")},
    }
    (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


def predict(model_dir, pilots):
    params = np.load(model_dir / "linear.npz")
    pilots = np.asarray(pilots, float)
    if (
        pilots.ndim != 2
        or pilots.shape[1] != len(params["pilots"])
        or np.isinf(pilots).any()
        or np.any(np.isfinite(pilots).sum(axis=1) < 12)
    ):
        raise ValueError(
            "Each row needs at least twelve finite values on the fixed sixteen-compound panel."
        )
    scaled = (np.where(np.isfinite(pilots), pilots, params["center"]) - params["center"]) / params[
        "scale"
    ]
    forecasts = {
        "logit_96": special.expit(scaled @ params["slope"] + params["intercept"]),
        "shared_landmark": LandmarkTransfer.load(model_dir / "shared.npz").predict(pilots),
    }
    if "weights" in params:
        link = LandmarkTransfer.load(model_dir / "shared_logit.npz")
        forecasts["shared_logit"] = special.expit(link.predict(pilots))
        corrected = [
            correct_offset(forecasts[name], params[name + "_offset"])
            for name in ("logit_96", "shared_logit")
        ]
        forecasts["bounded_candidate"] = sum(w * m for w, m in zip(params["weights"], corrected))
        forecasts["logit_96_corrected"] = corrected[0]
    return forecasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("study", type=Path)
    infer = commands.add_parser("predict")
    infer.add_argument("model", type=Path)
    infer.add_argument(
        "pilot_csv", type=Path, help="sample_id followed by 16 Broad master compound IDs"
    )
    infer.add_argument("output_csv", type=Path)
    infer.add_argument("--method", default="shared_landmark")
    args = parser.parse_args()
    if args.command == "export":
        export(args.study)
    else:
        measurements = pd.read_csv(args.pilot_csv, index_col="sample_id")
        axes = np.load(args.model / "linear.npz")
        expected = axes["pilots"].astype(str)
        if measurements.index.has_duplicates or set(measurements.columns) != set(expected):
            raise ValueError(
                "Expected unique sample identifiers and exactly the fixed pilot compound IDs"
            )
        models = predict(args.model, measurements.loc[:, expected].to_numpy())
        if args.method not in models:
            raise ValueError(f"Available methods: {sorted(models)}")
        pd.DataFrame(models[args.method], index=measurements.index, columns=axes["targets"]).to_csv(
            args.output_csv
        )
