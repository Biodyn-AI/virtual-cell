"""Recompute all split losses and cross-check predictions against original archives in four modalities."""

import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path
import numpy as np


def original(archives, name):
    if name.startswith("genetic_"):
        source = archives / "2026-12-06-superiority-dependency"
        panel = name.split("_")[-1]
        f = np.load(source / f"{panel}_forecasts.npz")
        o = np.load(source / f"{panel}_held.npz")
        pred = f["values"]
        names = f["names"].tolist()
        return (
            o["observed"],
            pred[names.index("coupled")],
            pred[names.index("equal_blend")],
            f["patients"],
            1.0,
        )
    if name == "protein_procan_A":
        source = archives / "2026-12-06-superiority-protein/rppa"
        f, o, i = (
            np.load(source / (piece + ".npz"))
            for piece in ("forecasts", "held", "inputs")
        )
        take = i["panel"] == "A"
        return (
            o["y"][take],
            f["transfer_stack"][take],
            f["augmented_direct_stack"][take],
            i["donor"][take],
            np.nanstd(i["y"], axis=0),
        )
    if name == "carbon_glucose":
        f = np.load(
            archives / "2026-12-06-superiority-carbon/previous_glucose_evaluation.npz"
        )
        return (
            f["truth"],
            f["carbon_pool_stack"],
            f["generic_stack"],
            f["groups"],
            6 / 17,
        )
    source = archives / "2026-12-06-superiority-time"
    if name == "mcf7_reserve_cobalt":
        p, o, i = (
            np.load(source / f"reserve_{suffix}.npz")
            for suffix in ("forecasts", "outcomes", "pilots")
        )
        take = (i["x"][:, 6] >= 0) & np.isfinite(o["y"]).all(1)
        names = p["methods"].tolist()
        pred = p["p"]
        return (
            o["y"][take],
            pred[names.index("state_stack"), take],
            pred[names.index("standard_stack"), take],
            p["families"][take],
            1.0,
        )
    p, o = (
        np.load(source / f"rpegeminin_{suffix}.npz")
        for suffix in ("predictions", "outcomes")
    )
    take = (o["groups"] == "rpegeminin/wee1i") & np.isfinite(o["y"]).all(1)
    names = p["methods"].tolist()
    pred = p["p"]
    return (
        o["y"][take],
        pred[names.index("scaled_conditional_horizon"), take],
        pred[names.index("raw_local_all_ridge_change"), take],
        o["ids"][take],
        1.0,
    )


def verify(archives, folder):
    summary = json.loads((folder / "scores.json").read_text())
    recomputed = 0
    worst = 0.0
    direct = {}
    for name, panel in summary.items():
        z = np.load(folder / (name + ".npz"))
        trace = np.load(folder / (name + "_splits.npz"))
        u = z["units"]
        curve = z["curve"]
        bank = z["bank"]
        order = trace["reference_order"]
        risks = trace["risk"]
        for k, size in enumerate((4, 8, 16)):
            for s, row in enumerate(order):
                if len(set(row)) != 16:
                    raise ValueError("Duplicate reference unit")
                test = np.array([i for i in range(len(u)) if i not in set(row)])
                ref = row[:size]
                assert set(u[ref]).isdisjoint(u[test])
                ref_risk = curve[ref].mean(axis=0)
                minimum = ref_risk.min()
                chosen = min(
                    (
                        i
                        for i, e in enumerate(ref_risk)
                        if abs(e - minimum) <= 1e-14 + 1e-12 * abs(minimum)
                    ),
                    key=lambda i: abs(50 - i),
                )
                wi = round(Fraction(size * int(chosen) + 400, size + 8))
                assert np.isclose(trace["weight"][k, s], wi / 100), (name, size, s, wi)
                hard = (
                    100
                    if ref_risk[-1] < ref_risk[0]
                    else 0 if ref_risk[0] < ref_risk[-1] else 50
                )
                selected = trace["selected_bank_index"][s, k]
                assert np.isclose(
                    bank[selected, ref].mean(), bank[:, ref].mean(axis=1).min()
                )
                vals = [
                    curve[test, i].mean() for i in (100, 0, 50, hard, chosen, wi)
                ] + [bank[selected, test].mean()]
                error = float(np.max(abs(risks[k, s] - vals)))
                worst = max(worst, error)
                assert error < 1e-6
                recomputed += len(vals)
        if name in (
            "genetic_prism",
            "genetic_gdsc2",
            "protein_procan_A",
            "carbon_glucose",
            "mcf7_reserve_cobalt",
            "rpegeminin_wee1i",
        ):
            y, m, b, g, scale = original(archives, name)
            g = g.astype(str)
            errors = []
            for k, size in enumerate((4, 8, 16)):
                w = trace["weight"][k, 0]
                test = ~np.isin(g, u[order[0]])
                rowloss = np.nanmean(
                    abs(w * m[test] + (1 - w) * b[test] - y[test]) / scale, axis=1
                )
                mae = np.mean(
                    [rowloss[g[test] == group].mean() for group in np.unique(g[test])]
                )
                errors.append(float(abs(mae - risks[k, 0, 5])))
            assert max(errors) < 1e-6
            direct[name] = max(errors)
    return {
        "scored_panels": len(summary),
        "policies_recalculated": recomputed,
        "max_abs_split_score_error": worst,
        "raw_forecast_replays_3_budgets": direct,
        "scores_sha256": hashlib.sha256(
            (folder / "scores.json").read_bytes()
        ).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    v = verify(a.archives, a.folder)
    (a.folder / "verification.json").write_text(json.dumps(v, indent=2) + "\n")
    print(v)
