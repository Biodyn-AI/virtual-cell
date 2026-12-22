"""Compare the R4 body assay to independent R1 and R1–3 measurements on the same held drugs."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from repeat_painting_euopenscreen_score import arrays
from repeat_painting_production_score import pattern_weights
from repeat_painting_scaffold_review import resample


def mean_complete(x):
    finite = np.isfinite(x).all(2)
    total = np.where(finite[:, :, None], x, 0).sum(axis=0)
    n = finite.sum(0)
    return (
        np.divide(
            total, n[:, None], out=np.full_like(total, np.nan), where=n[:, None] > 0
        ),
        n,
    )


def review(root):
    suite = "euopenscreen_plate"
    plate = root / suite
    chemistry = pd.read_csv(
        root / "euopenscreen/chemistry.csv.gz", dtype=str
    ).set_index("id")
    full = np.load(root / "euopenscreen/truth.npz")
    restricted = np.load(plate / "truth.npz")
    src = np.load(plate / "inputs.npz")
    summary = json.loads((root / "alignment" / suite / "all_scores.json").read_text())
    output = {}
    for s in (22, 23, 24):
        core = plate / "forecasts.npz"
        with np.load(core) as bank:
            ids = bank[f"ids{s}"]
            features = src["features"][:8]
        idx = pd.Index(full["ids"]).get_indexer(ids)
        assert np.all(idx >= 0)
        raw = full[f"profile{s}"][:, idx, :8]
        rep = full[f"batches{s}"]
        target, n4 = mean_complete(raw[rep == "R4"])
        independent, _ = mean_complete(restricted[f"profile{s}"][:, idx, :8])
        np.testing.assert_allclose(target, independent, equal_nan=True)
        r1, n1 = mean_complete(raw[rep == "R1"])
        prior, n3 = mean_complete(raw[rep != "R4"])
        bank_pred = {}
        for family, path, names in [
            (
                "foundation",
                root / "foundation" / suite / f"site{s}.npz",
                ["direct_median", "hybrid_spatial_stack", "hybrid_uncorrected"],
            ),
            (
                "replicate",
                plate / "replicate_aware/forecasts.npz",
                ["replicate_ensemble", "mean_first_ensemble", "well_only_ensemble"],
            ),
            ("virtual", core, ["coupled_shape", "zero"]),
            (
                "alignment",
                root / "alignment" / suite / "predictions.npz",
                ["alignment_stack", "feature_specific_stack"],
            ),
            (
                "spatial",
                root / "spatial" / suite / "forecasts.npz",
                ["tail_spatial_stack"],
            ),
        ]:
            methods, v = arrays(path, ids, s)
            for name in names:
                if name in methods:
                    bank_pred[family + "/" + name] = v[:, methods.index(name)]
        top = min(summary[str(s)]["mae"], key=summary[str(s)]["mae"].get)
        if top not in bank_pred:
            if top == "fixed_half_project_alignment":
                bank_pred[top] = 0.5 * (
                    bank_pred["virtual/coupled_shape"]
                    + bank_pred["alignment/alignment_stack"]
                )
            else:
                fam, name = top.split("/", 1)
                path = (
                    core
                    if fam == "virtual"
                    else root
                    / fam
                    / suite
                    / ("predictions.npz" if fam == "alignment" else "forecasts.npz")
                )
                if fam == "replicate":
                    path = plate / "replicate_aware/forecasts.npz"
                elif fam == "foundation":
                    path = root / fam / suite / f"site{s}.npz"
                labels, v = arrays(path, ids, s)
                bank_pred[top] = v[:, labels.index(name)]
        reports = {}
        for name, reference, n in [
            ("single_R1_body", r1, n1),
            ("mean_R1_R2_R3_bodies", prior, n3),
        ]:
            ok = (n4 > 0) & (n > 0)
            t = target[ok]
            r = reference[ok]
            held = ids[ok]
            base = np.abs(t - r)
            rx = pattern_weights(
                np.where((rep == "R4")[:, None, None], raw, np.nan)[:, ok],
                full[f"plates{s}"],
            )
            rx = rx[rx.sum(1) > 0]
            donor = pattern_weights(src["profile21"][:, idx[ok]], src["plates21"])
            g = chemistry.loc[held].scaffold.to_numpy()
            entry = dict(
                paired=len(t),
                mean_technical_observations=float(n[ok].mean()),
                mae=float(base.mean()),
                mae_by_feature=dict(zip(features, base.mean(0).tolist())),
                models={},
            )
            for k, v in bank_pred.items():
                absolute = np.abs(t - v[ok])
                delta = (base - absolute).mean(1)
                draws = resample(
                    delta[:, None], g, [donor, rx], 4000, np.random.default_rng(21675)
                )[:, 0]
                entry["models"][k] = dict(
                    mae=float(absolute.mean()),
                    mae_by_feature=dict(zip(features, absolute.mean(0).tolist())),
                    model_gain_over_measured_repeat=float(delta.mean()),
                    gain_ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
                    gain_ci97_5=np.quantile(draws, [0.0125, 0.9875]).tolist(),
                )
            reports[name] = entry
        output[str(s)] = reports
    dest = root / "alignment" / suite / "measured_reference.json"
    dest.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for s, z in output.items():
        print(s, [(k, round(v["mae"], 5), v["paired"]) for k, v in z.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    review(p.parse_args().root)
