"""Seal and score every registered Oslo and Heidelberg missing-dose forecast."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_drug_aml_followup_stack import BASIS, apply_weights
from repeat_drug_aml_forecast import run as historical_bank
from repeat_drug_aml_public import patient_copula
from repeat_drug_data import digest, write_json
from repeat_drug_sequential import crossed_gain
from repeat_drug_tabicl_boosting import fit_one
from repeat_drug_tabicl_score import assess


def local_tree(folder):
    with (
        np.load(folder / "local_inputs.npz") as data,
        np.load(folder / "local_native.npz") as native,
    ):
        f = native["family"][native["training"]]
        inner = np.array(
            [
                int.from_bytes(
                    hashlib.sha256(("drug-boost-v1/" + v).encode()).digest()[:8], "big"
                )
                % 5
                == 0
                for v in f
            ]
        )
        preds = []
        for engine in ("xgboost", "lightgbm", "catboost"):
            for prior in ("linear", "hill"):
                fitted, _ = fit_one(
                    engine,
                    "mae",
                    data["train_X"],
                    data["train_y"] - data["train_" + prior],
                    f,
                    inner,
                    data["test_X"],
                )
                preds.append(fitted + data["test_" + prior])
    np.savez_compressed(
        folder / "local_residual_trees.npz", three_engine=np.mean(preds, axis=0)
    )


def freeze(folder):
    locked = json.loads((folder / "selected_procedure.json").read_text())
    source = json.loads((folder / "source_ensemble_weights.json").read_text())
    if (
        locked["plan_sha256"] != digest(folder / "frozen_plan.md")
        or locked["basis"] != list(BASIS)
        or source["basis"] != list(BASIS)
        or source["plan_sha256"] != locked["plan_sha256"]
    ):
        raise ValueError("Procedures or registered prior changed")
    for key, h in source["panels"].items():
        if digest(folder / "development" / key) != h:
            raise ValueError("Prior training outcomes changed")
    historical_bank(folder, "freeze")
    files = [
        "selected_procedure.json",
        "source_ensemble_weights.json",
        "forecast_seal.json",
        "input_seal.json",
        "patient_roster_seal.json",
        "forecasts.npz",
        "local_tabicl.npz",
        "local_residual_trees.npz",
        "tabdpt.npz",
    ] + [f"kumo_{s}.npz" for s in ("small", "medium", "large")]
    with np.load(folder / "forecasts.npz") as base:
        candidates = dict(zip(base["names"].tolist(), base["values"], strict=True))
        identities = {k: base[k] for k in ("site", "family", "drug", "registry_index")}
    for name in (
        "kumo_small",
        "kumo_medium",
        "kumo_large",
        "tabdpt",
        "local_tabicl",
        "local_residual_trees",
    ):
        with np.load(folder / (name + ".npz")) as file:
            for key in file.files:
                candidates[name + "_" + key] = file[key]
    with np.load(folder / "native.npz") as native:
        candidates["copula_1"] = patient_copula(native, 1)
        candidates["copula_3"] = patient_copula(native, 3)
    matrix = np.stack([candidates[k] for k in BASIS])
    candidates["public_median"] = np.median(matrix[:3], axis=0)
    candidates["15pct_three_components"] = 0.85 * matrix[0] + 0.15 * matrix[3]
    candidates.update(apply_weights(matrix, source["weights"]))
    predictions = np.stack(list(candidates.values()))
    names = list(candidates)
    if (
        predictions.shape[1] != len(identities["registry_index"])
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Incomplete external prediction bank")
    np.savez_compressed(
        folder / "followup_forecasts.npz", names=names, values=predictions, **identities
    )
    write_json(
        folder / "followup_forecast_seal.json",
        {
            "methods": len(names),
            "rows": len(identities["registry_index"]),
            "selected": locked["selected"],
            "parts": {k: digest(folder / k) for k in files},
            "forecasts": digest(folder / "followup_forecasts.npz"),
        },
    )


def score(folder):
    lock = json.loads((folder / "followup_forecast_seal.json").read_text())
    nom = lock["selected"]
    if digest(folder / "followup_forecasts.npz") != lock["forecasts"] or any(
        digest(folder / k) != v for k, v in lock["parts"].items()
    ):
        raise ValueError("External numeric freeze changed")
    outputs = {}
    with (
        np.load(folder / "followup_forecasts.npz") as bank,
        np.load(folder / "truth.npz") as truth,
    ):
        if not np.array_equal(bank["registry_index"], truth["registry_index"]):
            raise ValueError("External forecast/target row mismatch")
        names = bank["names"].tolist()
        idx = names.index(nom)
        for lab in np.unique(bank["site"]):
            available = bank["site"] == lab
            m = available & np.isfinite(truth["actual"])
            v = bank["values"][:, m]
            y = truth["actual"][m]
            f = bank["family"][m]
            d = bank["drug"][m]
            out = assess(names, v, y, f, d, candidate=nom, original_names=names[:48])
            out["rank"] = 1 + sum(e < out["mae"][nom] for e in out["mae"].values())
            out["missing_held_centers"] = int(available.sum() - m.sum())
            seq = crossed_gain(v, y, f, d, idx, 0.05 / (9 * 10))
            if seq["lower_one_sided"] > 0:
                seq = crossed_gain(v, y, f, d, idx, 0.05 / (9 * 10), 30000)
            out["sequential"] = seq
            out["role"] = "secondary" if lab == "Heidelberg validation" else "primary"
            out["named_comparisons"] = {}
            for k in (
                *BASIS,
                "log_linear",
                "curve_fit_4pl",
                "robust_stack",
                "three_engine_residual_mean",
                "without_copula",
                "public_average",
                "public_median",
                "minimax",
                "pooled_mae",
                "local_tabicl_median",
                "local_residual_trees_three_engine",
            ):
                w = v[[idx, names.index(k)]]
                lo = crossed_gain(w, y, f, d, 0, 0.0125)
                hi = crossed_gain(w, y, f, d, 0, 0.9875)
                out["named_comparisons"][k] = {
                    "gain": lo["gain"],
                    "CI97.5": [lo["lower_one_sided"], hi["lower_one_sided"]],
                }
            outputs[lab] = out
    write_json(
        folder / "followup_scores.json",
        {
            "selected": nom,
            "sites": outputs,
            "forecasts_sha256": lock["forecasts"],
            "truth_sha256": digest(folder / "truth.npz"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=["local_tree", "freeze", "score"])
    o = p.parse_args()
    {"local_tree": local_tree, "freeze": freeze, "score": score}[o.stage](o.folder)
