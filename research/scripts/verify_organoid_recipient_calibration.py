"""Recompute the current-donor organoid calibration results from released screen rows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p, tissues):
    """The registered metric pools within-gene cross-products after donor centering."""
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("This independent replay requires fully measured panel arrays")
    p = p.astype(float)
    out = {"mae": float(abs(y - p).mean(axis=1).mean())}
    for name, labels in (("specificity", np.zeros(len(y))), ("within_tissue", tissues)):
        xx = xy = yy = 0.0
        for group in np.unique(labels):
            a, b = y[labels == group], p[labels == group]
            a, b = a - a.mean(0), b - b.mean(0)
            xx += np.sum(a * a)
            xy += np.sum(a * b)
            yy += np.sum(b * b)
        out[name] = float(xy / (xx * yy) ** 0.5) if yy > 1e-14 else 0.0
    return out


def l1_weight(y, level, deviation):
    """Find the zero of the convex absolute-loss derivative independently by bisection."""
    low, high = 0.0, 1.0
    for _ in range(48):
        w = (low + high) / 2
        derivative = (
            (deviation * np.sign(level + w * deviation - y)).mean(axis=1).mean()
        )
        if derivative > 0:
            high = w
        else:
            low = w
    return (low + high) / 2


def independent_mix(A, B, C, Y):
    # Optimize on two free coordinates of the simplex. A fresh start and the reduced parameterization
    # make this independent of the production optimizer, so tied solutions can have small differences.
    d = np.column_stack(((A - C).ravel(), (B - C).ravel()))
    resid = (Y - C).ravel()

    def fn(w):
        delta = d @ w - resid
        return abs(delta).mean(), d.T @ np.sign(delta) / len(delta)

    fit = minimize(
        fn,
        [1 / 3, 1 / 3],
        method="SLSQP",
        jac=True,
        bounds=[(0, 1)] * 2,
        constraints={
            "type": "ineq",
            "fun": lambda w: 1 - sum(w),
            "jac": lambda w: np.array([-1.0, -1.0]),
        },
        options={"ftol": 1e-10, "maxiter": 160},
    )
    weights = np.r_[fit.x, 1 - sum(fit.x)]
    return weights


def local_weight(a, b, y):
    delta = (a - b).ravel()
    rat = (y - b).ravel()
    use = abs(delta) > 1e-12
    order = np.argsort(rat[use] / delta[use])
    ratio = rat[use][order] / delta[use][order]
    w = abs(delta[use])[order]
    return np.clip(ratio[np.searchsorted(np.cumsum(w), w.sum() / 2)], 0, 1)


def medians_without_one(y):
    n = len(y)
    v = np.sort(y, axis=0)
    m = n - 1

    def kth(k):
        return np.where(y > v[k], v[k], v[k + 1])

    return (kth((m - 1) // 2) + kth(m // 2)) / 2


def nested_anchor_refits(p, panel):
    folder = p / "analyses/2026-12-05-organoid-recipient-current36"
    with (
        np.load(folder / "training.npz") as z,
        np.load(folder / panel / "anchor_forecast.npz") as a,
    ):
        ix = {g: i for i, g in enumerate(z["genes"])}
        g = a["genes"]
        y = z["train_y"][:, [ix[v] for v in g]]
        expected = {
            k: a[k]
            for k in (
                "anchor_local",
                "anchor_433",
                "training_anchor_local",
                "training_anchor_433",
            )
        }
    with np.load(
        p / "source-archives/2026-12-05-broad-nextgen-index/control_433_gene_mean.npz"
    ) as a:
        ix = {v: i for i, v in enumerate(a["symbol"])}
        control = a["mean"][[ix[v] for v in g]]
    report = {}
    # Refit final anchors and every outer fold using the remaining 35 donors.
    for hold in ["all", *range(len(y))]:
        Y = y if hold == "all" else np.delete(y, hold, axis=0)
        A = ((Y.sum(0) - Y) / (len(Y) - 1)).astype("f4")
        B = medians_without_one(Y).astype("f4")
        C = np.broadcast_to(control, Y.shape)
        gmean = Y.mean(0).astype("f4")
        gmed = np.median(Y, axis=0).astype("f4")
        strata = np.searchsorted(np.quantile(Y.std(0), [0.25, 0.5, 0.75]), Y.std(0))
        l0 = local_weight(A, B, Y)
        w0 = independent_mix(A, B, C, Y)
        levels = {k: np.empty(len(g)) for k in ("local", "433")}
        for level in range(4):
            mask = strata == level
            X, W, V, T = [k[:, mask] for k in (A, B, C, Y)]
            l = (l0 + local_weight(X, W, T)) / 2
            w = (w0 + independent_mix(X, W, V, T)) / 2
            levels["local"][mask] = l * gmean[mask] + (1 - l) * gmed[mask]
            levels["433"][mask] = (
                w[0] * gmean[mask] + w[1] * gmed[mask] + w[2] * control[mask]
            )
        report[str(hold)] = {}
        for k, v in levels.items():
            tgt = (
                expected["anchor_" + k]
                if hold == "all"
                else expected["training_anchor_" + k][hold]
            )
            report[str(hold)][k] = {
                "mean_abs": float(abs(v - tgt).mean()),
                "max_abs": float(abs(v - tgt).max()),
            }
    return report


def run(root, output, panels, refit=False):
    src = root / "source-archives"
    raw_path = src / "2026-12-05-broad-nextgen-index/organoid_94_gene_effect.npz"
    folder = root / "analyses/2026-12-05-organoid-recipient-current36"
    cross = (
        src
        / "2026-12-05-broad-organoid-cohort-metadata/broad_organoid_26q3_crosswalk.csv"
    )
    with cross.open() as stream:
        rows = list(csv.DictReader(stream))
    specs = json.loads((folder / "training.json").read_text())
    source_sha = {
        str(f.name): sha(f) for f in [raw_path, folder / "training.npz", cross]
    }
    assert source_sha[raw_path.name] == specs["release_sha256"]
    assert source_sha["training.npz"] == specs["train_sha256"]
    with np.load(raw_path) as bank:
        observed = bank["gene_effect"]
        raw_genes = bank["symbol"].tolist()
        sr = dict(zip(bank["screen"], range(len(observed))))
        archived = dict(zip(bank["screen"], bank["model"]))
    assert all(archived[r["ScreenID"]] == r["ManuscriptModelID"] for r in rows)
    # ScreenID is the stable experiment identifier even when the current model assignment changes.
    with np.load(folder / "training.npz") as bank:
        units = bank["units"]
        train_y = bank["train_y"]
        all_genes = bank["genes"].tolist()
    sets = {
        grp: [r for r in rows if r["HistoricalPanel"] == grp]
        for grp in ("previously_measured_40", "previously_unexposed_44")
    }
    cal, held = sets.values()
    by_donor = {}
    for r in cal:
        by_donor.setdefault(r["PatientID"], []).append(sr[r["ScreenID"]])
    assert len(cal) == 40 and len(by_donor) == 36 and set(units[:36]) == set(by_donor)
    assert len(held) == 44 and not (set(by_donor) & {r["PatientID"] for r in held})
    raw_lookup = {g: i for i, g in enumerate(raw_genes)}
    assert len(raw_lookup) == len(raw_genes)
    expected = np.stack([observed[by_donor[u]].mean(axis=0) for u in units[:36]])[
        :, [raw_lookup[g] for g in all_genes]
    ]
    train_max = float(np.max(abs(expected - train_y)))
    assert train_max < 1e-10
    current = {r["PatientID"]: r for r in held}
    assert len(current) == len(held)
    train_lookup = {g: i for i, g in enumerate(all_genes)}
    report = {
        "hashes": source_sha,
        "source_patients": len(by_donor),
        "source_screens": len(cal),
        "calibration_raw_mean_max_abs": train_max,
        "panels": {},
    }
    for panel in panels:
        sub = folder / panel
        seal = json.loads((sub / "seal.json").read_text())
        forecasts = sub / seal["file"]
        assert (
            sha(forecasts) == seal["sha256"]
            and seal["training_sha256"] == source_sha["training.npz"]
        )
        with np.load(forecasts) as bank:
            genes, donor_ids, tissues = bank["genes"], bank["units"], bank["tissue"]
            names = bank["methods"].tolist()
            preds = bank["forecasts"]
        assert len(donor_ids) == 44 and set(current) == set(donor_ids)
        # Cohort-specific display labels may change. The tissue partition must be unchanged.
        modern_tissues = np.array([current[u]["OncotreeLineage"] for u in donor_ids])
        assert np.array_equal(
            tissues[:, None] == tissues, modern_tissues[:, None] == modern_tissues
        )
        y = observed[
            np.ix_(
                [sr[current[u]["ScreenID"]] for u in donor_ids],
                [raw_lookup[g] for g in genes],
            )
        ]
        ycal = train_y[:, [train_lookup[g] for g in genes]]
        scores = {}
        checks = {}
        anchor_info = {}
        strict = np.array(
            [
                current[u]["ManuscriptModelID"] == current[u]["ModelID"]
                for u in donor_ids
            ]
        )
        assert strict.sum() == 43
        for label, mask in (
            ("all44", np.ones(len(strict), dtype=bool)),
            ("strict43", strict),
        ):
            scores[label] = {
                name: metrics(y[mask], pred[mask], tissues[mask])
                for name, pred in zip(names, preds)
            }
        for name, ref in (
            ("calibration_mean", ycal.mean(0)),
            ("calibration_median", np.median(ycal, axis=0)),
        ):
            checks[name + "_max_abs"] = float(
                np.max(abs(preds[names.index(name)] - ref))
            )
        locked = preds[names.index("registered_ensemble")].astype(float)
        hashes = {"forecasts": seal["sha256"]}
        for filename, tag in (
            ("anchor_forecast.npz", "anchor"),
            ("robustness_forecast.npz", "robustness"),
        ):
            path = sub / filename
            if not path.exists():
                continue
            hashes[tag] = sha(path)
            if tag == "anchor":
                assert (
                    hashes[tag]
                    == json.loads((sub / "anchor_seal.json").read_text())["sha256"]
                )
            with np.load(path) as bank:
                assert np.array_equal(bank["units"], donor_ids) and np.array_equal(
                    bank["genes"], genes
                )
                extras = dict(zip(bank["methods"], bank["forecasts"]))
                for name, pred in extras.items():
                    # Saved forecast variants use mixed precision. The registered comparison
                    # quantizes every forecast to float32 before computing donor statistics.
                    pred = pred.astype(np.float32)
                    for label, mask in (
                        ("all44", np.ones(len(strict), dtype=bool)),
                        ("strict43", strict),
                    ):
                        scores[label][str(name)] = metrics(
                            y[mask], pred[mask], tissues[mask]
                        )
                if tag == "anchor":
                    for kind in ("433", "local"):
                        weight = l1_weight(
                            ycal,
                            bank["training_anchor_" + kind],
                            bank["training_deviations"],
                        )
                        saved = bank["weight_" + kind].item()
                        prod = bank["anchor_" + kind] + weight * (
                            locked - bank["center"]
                        )
                        anchor_info[kind] = {
                            "independent_weight": weight,
                            "saved_weight": saved,
                            "max_abs_weight_difference": abs(weight - saved),
                            "max_held_forecast_reassembly_error": float(
                                abs(prod - extras["anchor_" + kind + "_fitted"]).max()
                            ),
                        }
        compared = {}
        for filename, label in (
            ("scores.json", "all44"),
            ("scores_exclude_ACH-003330.json", "strict43"),
            ("scores_anchor.json", "all44"),
            ("scores_anchor_exclude_ACH-003330.json", "strict43"),
        ):
            if (sub / filename).is_file():
                producer = json.loads((sub / filename).read_text())["methods"]
                compared[filename] = {
                    "comparisons": 3 * len(producer),
                    "max_absolute_difference": max(
                        abs(scores[label][method][m] - vals[m])
                        for method, vals in producer.items()
                        for m in ("mae", "specificity", "within_tissue")
                    ),
                }
                assert compared[filename]["max_absolute_difference"] < 2e-8
        independent_levels = nested_anchor_refits(root, panel) if refit else {}
        report["panels"][panel] = dict(
            nested_static_anchor_refits=independent_levels,
            genes=len(genes),
            hashes=hashes,
            raw_controls=checks,
            anchor_assembly=anchor_info,
            producer_agreement=compared,
            scores=scores,
        )
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panels", nargs="+", default=["published", "all"])
    parser.add_argument("--refit-static-anchors", action="store_true")
    a = parser.parse_args()
    run(a.root, a.out, a.panels, a.refit_static_anchors)
