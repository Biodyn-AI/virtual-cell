"""Score frozen central-dose predictions from two independent raw assay releases."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from repeat_drug_data import digest, write_json
from repeat_drug_review import interval


def seal(folder):
    saved = folder / "forecasts.npz"
    with np.load(saved) as f:
        bundle = dict(f)
    peers = ["curve_fit_4pl", "isotonic_interpolation", "drug_history"]
    names = bundle["names"].tolist()
    if not any(n in names for n in peers):
        # Three transparent rivals require no numerical receiving outcome.
        with np.load(folder / "inputs.npz") as f:
            q = ~f["training"]
            train = ~q
            y = f["target_train"]
            xs = f["concentrations_log10"][q]
            u = f["neighbors"][q]
            site = f["site"]
            drug = f["drug"]
        t = (xs - xs[:, :1]) / (xs[:, -1:] - xs[:, :1])
        basic = []
        for i, j in enumerate(np.flatnonzero(q)):
            x = t[i, [0, 1, 3, 4]]
            observed = u[i]
            mid = t[i, 2]

            def values(v, z):
                bottom, span, center, slope = v
                return bottom + span * expit((center - z) * slope)

            fit = least_squares(
                lambda v: values(v, x) - observed,
                x0=[0.1, 0.9, 0.5, 7.0],
                bounds=([-0.6, 0.0, -0.8, 0.03], [1.5, 1.8, 1.8, 85.0]),
                max_nfev=200,
            )
            iso = IsotonicRegression(increasing=False).fit(x, observed)
            idx = train & (site == site[j]) & (drug == drug[j])
            fallback = train & (drug == drug[j])
            historical = (
                y[idx] if idx.any() else y[fallback] if fallback.any() else y[train]
            )
            basic.append(
                [values(fit.x, mid), iso.predict([mid])[0], np.nanmedian(historical)]
            )
        bundle["names"] = np.array(names + peers)
        bundle["values"] = np.r_[bundle["values"], np.array(basic, dtype="f4").T]
        np.savez_compressed(saved, **bundle)
    write_json(
        folder / "seal.json",
        {
            n: digest(folder / n)
            for n in (
                "forecasts.npz",
                "inputs.npz",
                "frozen_plan.md",
                "cohort.json",
                "truth_roster.json",
                "frozen_code/repeat_drug_dose.py",
            )
        },
    )


def review(folder):
    for name, value in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / name) != value:
            raise ValueError(f"Changed seal for {name}")
    roster = json.loads((folder / "truth_roster.json").read_text())
    raw = {
        s: pd.read_csv(
            folder / "source" / f"{s}_viability.tsv", sep="\t", index_col=0
        ).to_numpy()
        for s in ("FIMM", "GRAY")
    }
    actual = np.array(
        [np.nanmean([raw[r["site"]][i, j] / 100 for i, j in r["raw"]]) for r in roster]
    )
    with np.load(folder / "forecasts.npz") as f, np.load(folder / "inputs.npz") as d:
        groups = f["families"]
        drugs = f["drugs"]
        sites = f["sites"]
        pred = f["values"].astype(float)
        names = f["names"].tolist()
        xs = d["concentrations_log10"][~d["training"]]
        assert np.array_equal(groups, [r["family"] for r in roster])
        assert np.array_equal(drugs, [r["drug"] for r in roster])
        assert np.array_equal(sites, [r["site"] for r in roster])
    active = names.index("shaped_stack")
    others = np.delete(np.arange(len(names)), active)
    scores = {}
    for s in ("FIMM", "GRAY"):
        mask = (sites == s) & np.isfinite(actual)
        p = pred[:, mask]
        y = actual[mask]
        g = groups[mask]
        chem = drugs[mask]
        ug, ref = np.unique(g, return_inverse=True)
        loss = abs(p - y[None])
        du = np.array([loss[:, ref == i].mean(1) for i in range(len(ug))]).T
        means = du.mean(1)
        best = others[means[others].argmin()]
        rng = np.random.default_rng(515327)
        draw = rng.integers(len(ug), size=(12000, len(ug)))
        bt = du[:, draw].mean(-1)
        keys, col = np.unique(chem, return_inverse=True)
        many = 3000
        dis = rng.multinomial(len(ug), np.ones(len(ug)) / len(ug), size=many)
        labs = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), size=many)
        weighted = np.zeros((len(names), many))
        n = np.zeros(many)
        for i in range(len(ug)):
            include = ref == i
            w = labs[:, col[include]].T
            total = w.sum(0)
            den = np.maximum(total, 1)
            weighted += ((loss[:, include] @ w) / den[None]) * dis[:, i]
            n += np.where(total > 0, dis[:, i], 0)
        weighted /= n[None]
        # Correct identity at fixed drug and grid; average repeated random rotations.
        keys2 = np.array(
            [
                str(c) + "/" + str(np.round(row, 5).tolist())
                for c, row in zip(chem, xs[mask])
            ]
        )
        shuffle = []
        for _ in range(75):
            alt = p[active].copy()
            for group in np.unique(keys2):
                loc = np.flatnonzero(keys2 == group)
                if len(loc) > 1:
                    alt[loc] = alt[rng.permutation(loc)]
            shuffle.append(
                np.array(
                    [np.mean(abs(alt[ref == i] - y[ref == i])) for i in range(len(ug))]
                )
                - du[active]
            )
        swap = np.mean(shuffle, axis=0)
        corr = {}
        for k, line in zip(names, p):
            per = []
            for key in keys:
                z = chem == key
                if z.sum() >= 5 and np.ptp(y[z]) > 0:
                    if np.ptp(line[z]) == 0:
                        per.append(0.0)
                    else:
                        per.append(
                            float(np.corrcoef(rankdata(y[z]), rankdata(line[z]))[0, 1])
                        )
            corr[k] = float(np.mean(per))
        duplicate = []
        for row in [r for r in roster if r["site"] == s]:
            obs = [
                raw[s][i, j] / 100 for i, j in row["raw"] if np.isfinite(raw[s][i, j])
            ]
            if len(obs) > 1:
                duplicate.append(
                    np.mean([abs(a - b) for i, a in enumerate(obs) for b in obs[:i]])
                )
        conventional = names.index("conventional_stack")
        scores[s] = {
            "families": len(ug),
            "drugs": len(keys),
            "measured_curves": len(y),
            "methods": len(names),
            "mae": dict(zip(names, means)),
            "candidate": names[active],
            "best": names[best],
            "gain": means[best] - means[active],
            "reselected_ci": interval(bt[others].min(0) - bt[active]),
            "fixed_best_ci": interval(bt[best] - bt[active]),
            "family_drug_reselected_ci": interval(
                weighted[others].min(0) - weighted[active]
            ),
            "gain_to_conventional": means[conventional] - means[active],
            "conventional_ci": interval(bt[conventional] - bt[active]),
            "within_drug_rank": corr,
            "swap_cost": float(swap.mean()),
            "swap_ci": interval(swap[draw].mean(1)),
            "replicate_sets": len(duplicate),
            "replicate_difference": float(np.mean(duplicate)) if duplicate else None,
        }
    np.savez_compressed(
        folder / "held.npz", actual=actual, families=groups, drugs=drugs, sites=sites
    )
    write_json(folder / "scores.json", scores)
    print(
        {
            s: {
                k: d[k]
                for k in (
                    "families",
                    "measured_curves",
                    "best",
                    "gain",
                    "reselected_ci",
                    "gain_to_conventional",
                    "swap_cost",
                )
            }
            for s, d in scores.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (seal if args.stage == "seal" else review)(args.folder)
