"""Calibrate sealed dose predictions on previously released, disjoint donor families."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_dose import solve_mix, unit_weights
from repeat_drug_tabicl_data import PANELS
from repeat_drug_tabicl_score import assess

NOMINEE = "hybrid_hierarchy"


def response_bins(neighbors, site, cal):
    measures = np.c_[
        neighbors[:, 0] - neighbors[:, -1], np.maximum(np.diff(neighbors), 0).sum(1)
    ]
    bins = np.zeros(len(cal), int)
    for s in np.unique(site):
        rows = site == s
        if not (rows & cal).any():
            raise ValueError("Missing site calibrators")
        high = measures[rows] > np.median(measures[rows & cal], axis=0)
        bins[rows] = 2 * high[:, 0].astype(int) + high[:, 1]
    return bins


def hierarchy(x, y, site, drug, family, bins, cal):
    if np.isfinite(y[~cal]).any() or not np.isfinite(y[cal]).all():
        raise ValueError("Expected hidden query labels")
    levels = ["global", "site", "compound", "site_response", "hierarchy"]
    estimates = {
        k: np.full((~cal).sum(), np.nan)
        for k in [*levels, "global_choice", "site_choice", "compound_choice", "equal"]
    }
    qx = x[~cal]
    qs = site[~cal]
    qd = drug[~cal]
    qb = bins[~cal]
    g = solve_mix(x[cal], y[cal], family[cal])
    estimates["global"] = qx @ g
    estimates["equal"] = qx.mean(1)

    def fit(mask, prior, size):
        n = len(set(family[mask]))
        if n == 0:
            return prior
        empirical = solve_mix(x[mask], y[mask], family[mask])
        return (n * empirical + size * prior) / (n + size)

    def choose(mask):
        return int((unit_weights(family[mask]) @ abs(x[mask] - y[mask, None])).argmin())

    estimates["global_choice"] = qx[:, choose(cal)]
    for s in np.unique(qs):
        prior = cal & (site == s)
        q = qs == s
        site_w = fit(prior, g, 120)
        estimates["site"][q] = qx[q] @ site_w
        estimates["site_choice"][q] = qx[q, choose(prior)]
        class_w = {b: fit(prior & (bins == b), site_w, 45) for b in np.unique(qb[q])}
        for b, w in class_w.items():
            target = q & (qb == b)
            estimates["site_response"][target] = qx[target] @ w
        for k in np.unique(qd[q]):
            both = prior & (drug == k)
            test = q & (qd == k)
            w = fit(both, site_w, 45)
            estimates["compound"][test] = qx[test] @ w
            estimates["compound_choice"][test] = qx[
                test, choose(both if both.any() else prior)
            ]
            for b in np.unique(qb[test]):
                target = test & (qb == b)
                weights = fit(both & (bins == b), (w + class_w[b]) / 2, 30)
                estimates["hierarchy"][target] = qx[target] @ weights
    return estimates


def shifted(x, y, site, drug, family, cal):
    # Median shifts are per method. Shrink sparse site/compound estimates to the site.
    resid = y[:, None] - x
    pooled = np.median(resid[cal], axis=0)
    out = x[~cal].copy()
    qs, qd = site[~cal], drug[~cal]
    for s in np.unique(qs):
        ix = cal & (site == s)
        n = len(set(family[ix]))
        a = (n * np.median(resid[ix], axis=0) + 120 * pooled) / (n + 120)
        for k in np.unique(qd[qs == s]):
            src = ix & (drug == k)
            n = len(set(family[src]))
            shift = (n * np.median(resid[src], axis=0) + 45 * a) / (n + 45) if n else a
            out[(qs == s) & (qd == k)] += shift
    return out


def freeze(root):
    out = root / "tabicl"
    dest = out / "transfer"
    seal = json.loads((out / "full_forecast_seal.json").read_text())
    if any(digest(out / k) != h for k, h in seal.items()):
        raise ValueError("Original prediction seal changed")
    reserve = set()
    parts = []
    source = {}
    names = []
    for p in PANELS:
        with np.load(out / p / "combined.npz") as z:
            reserve.update(z["family"][~z["historical"]])
    for p in PANELS:
        old = root / p / "held.npz"
        source[str(old.relative_to(root))] = digest(old)
        with (
            np.load(out / p / "combined.npz") as z,
            np.load(old) as hist,
            np.load(out / p / "inputs.npz") as inputs,
        ):
            if not np.array_equal(
                inputs["features"][5:9],
                ["viability_1", "viability_2", "viability_4", "viability_5"],
            ):
                raise ValueError("Visible response columns changed")
            previous = z["historical"]
            include = ~previous | ~np.isin(z["family"], list(reserve))
            truth = np.full(len(include), np.nan)
            truth[previous] = hist["actual"]
            if not np.array_equal(z["family"][previous], hist["families"]):
                raise ValueError("Calibration identity mismatch")
            bank = z["names"].tolist()
            if parts and bank != names:
                raise ValueError("Base columns differ between panels")
            names = bank
            parts.append(
                [
                    v[include]
                    for v in (
                        z["values"].T,
                        truth,
                        z["site"],
                        z["drug"],
                        z["family"],
                        inputs["test_X"][:, 5:9],
                        previous,
                        z["strictly_new"],
                        np.full(len(include), p),
                    )
                ]
            )
    x, y, site, drug, family, neighbors, cal, strict, panel = [
        np.concatenate(v) for v in zip(*parts)
    ]
    if set(family[cal]) & set(family[~cal]) or np.isfinite(y[~cal]).any():
        raise ValueError("Donor calibration leakage")
    bins = response_bins(neighbors, site, cal)
    predictions = {k: x[~cal, i] for i, k in enumerate(names)}
    small = [
        i
        for i, k in enumerate(names)
        if k.startswith("tabicl_")
        or k in ("robust_stack", "shaped_stack", "boosted_generic_stack")
    ]
    if len(small) != 9:
        raise ValueError("Incomplete hybrid components")
    for label, idx in [
        ("hybrid", small),
        ("all_55", np.arange(len(names))),
        ("original_48", np.arange(48)),
    ]:
        for tag, pred in hierarchy(
            np.ascontiguousarray(x[:, idx]), y, site, drug, family, bins, cal
        ).items():
            predictions[label + "_" + tag] = pred
    biases = shifted(x, y, site, drug, family, cal)
    for i, k in enumerate(names):
        predictions["bias_" + k] = biases[:, i]
    vals = np.stack(list(predictions.values()))
    if not np.isfinite(vals).all():
        raise ValueError("Missing calibrated predictions")
    np.savez_compressed(
        dest / "forecasts.npz",
        names=list(predictions),
        values=vals,
        family=family[~cal],
        site=site[~cal],
        drug=drug[~cal],
        panel=panel[~cal],
        strictly_new=strict[~cal],
    )
    write_json(
        dest / "seal.json",
        {
            "sources": source,
            "parent": digest(out / "full_forecast_seal.json"),
            "plan": digest(dest / "frozen_plan.md"),
            "forecasts": digest(dest / "forecasts.npz"),
            "code": digest(Path(__file__)),
            "calibration": {
                s: {
                    "families": len(set(family[cal & (site == s)])),
                    "curves": int((cal & (site == s)).sum()),
                }
                for s in np.unique(site)
            },
            "reserve_overlap": 0,
        },
    )


def score(root):
    out = root / "tabicl"
    dest = out / "transfer"
    seal = json.loads((dest / "seal.json").read_text())
    if (
        digest(dest / "forecasts.npz") != seal["forecasts"]
        or digest(out / "full_forecast_seal.json") != seal["parent"]
    ):
        raise ValueError("Transfer seal mismatch")
    lookup = {}
    for panel in PANELS:
        with np.load(out / panel / "scored_truth.npz") as z:
            for site, f, d, y in zip(
                z["site"][~z["historical"]],
                z["family"][~z["historical"]],
                z["drug"][~z["historical"]],
                z["actual"][~z["historical"]],
            ):
                lookup[site, f, d] = y
    reports = {}
    with np.load(dest / "forecasts.npz") as z:
        names = z["names"].tolist()
        y = np.array(
            [lookup[s, f, d] for s, f, d in zip(z["site"], z["family"], z["drug"])]
        )
        for site in np.unique(z["site"]):
            for tag, group in [
                ("new", np.ones(len(y), bool)),
                ("strict", z["strictly_new"]),
            ]:
                use = (z["site"] == site) & group
                item = assess(
                    names,
                    z["values"][:, use],
                    y[use],
                    z["family"][use],
                    z["drug"][use],
                    candidate=NOMINEE,
                    original_names=names[:55],
                )
                reports.setdefault(site, {})[tag] = item
    write_json(
        dest / "scores.json",
        {
            "candidate": NOMINEE,
            "additional_calibration": seal["calibration"],
            "study_scores": reports,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (freeze if a.stage == "freeze" else score)(a.root)
