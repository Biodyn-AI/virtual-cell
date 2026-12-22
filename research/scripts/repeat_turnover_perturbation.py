"""Issue paired protein-retention effect forecasts from two masked perturbation arms."""

import argparse
import warnings
from pathlib import Path

import numpy as np
from repeat_peptide_turnover_transfer_fit import PUBLIC
from repeat_turnover_external_data import digest
from repeat_turnover_recovery_weights import gene_folds
from repeat_turnover_sparse_source import save_json, save_npz
from scipy import sparse
from scipy.optimize import linprog
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ORIGINAL = "2026-12-07-repeat-turnover-cambridge-nagoya"
SITES = {"cambridge": "cambridge_gc7", "nagoya": "nagoya_ko"}
NOMINEE = "kinetic/common_stable_reliability"
TASKS = ("classical", *PUBLIC)


def pair_rows(a, b):
    if any(len(set(z["ids"])) != len(z["ids"]) for z in (a, b)):
        raise ValueError("Duplicate arm gene")
    genes, i, j = np.intersect1d(a["ids"], b["ids"], return_indices=True)
    if not np.array_equal(a["anchor"][i], b["anchor"][j]):
        raise ValueError("Inconsistent gene roles between conditions")
    return genes, a["anchor"][i], i, j


def stable_projection(q, stable):
    movable = 1 - stable
    surviving = np.divide(q - stable, movable, out=np.zeros_like(q), where=movable > 0)
    return stable + movable * surviving**4


def lad(x, y, query):
    if np.ptp(x) <= 1e-14:
        return np.full(len(query), np.median(y))
    # Positive and negative residual coordinates give a sparse least-absolute-deviation fit.
    ident = sparse.eye(len(x), format="csc")
    matrix = sparse.hstack([np.c_[np.ones(len(x)), x], ident, -ident], format="csc")
    fit = linprog(
        np.r_[0, 0, np.ones(2 * len(x))],
        A_eq=matrix,
        b_eq=y,
        bounds=[(None, None), *[(0, None)] * (1 + 2 * len(x))],
        method="highs",
    )
    if not fit.success:
        raise ValueError("Paired kinetic calibration failed: " + fit.message)
    return fit.x[0] + fit.x[1] * query


def kinetic_bank(early, late, role):
    if np.isfinite(late[~role]).any():
        raise ValueError("A held 24-hour observation entered the paired fit")
    fit = role & np.isfinite(late).all(axis=1)
    if fit.sum() < 5:
        raise ValueError("Insufficient independent paired calibrators")
    q = np.nanmedian(early, axis=2)
    if not np.isfinite(q).all():
        raise ValueError("A gene lacks its registered early landmark")
    delta = (late[:, 1] - late[:, 0])[fit]
    powers = {t: q[:, 1] ** t - q[:, 0] ** t for t in (1, 2, 4, 8)}
    bank = {
        "null/zero": np.zeros(len(q)),
        "null/median": np.full(len(q), np.median(delta)),
        "null/mean": np.full(len(q), np.mean(delta)),
    }
    bank.update({"power/" + str(t): v for t, v in powers.items()})
    for t, v in powers.items():
        bank["power/calibrated_" + str(t)] = lad(v[fit], delta, v)
    bank["power/mean"] = np.mean(list(powers.values()), axis=0)
    chosen = min(powers, key=lambda t: (abs(powers[t][fit] - delta).mean(), t))
    bank["power/selected"] = powers[chosen]
    proportion = min(
        (0, 0.25, 0.5, 0.75),
        key=lambda h: (
            abs(
                stable_projection(q[fit], h * q[fit].min(1)[:, None]) - late[fit]
            ).mean(),
            h,
        ),
    )
    stable = proportion * q.min(1)
    projected = stable_projection(q, stable[:, None])
    d = projected[:, 1] - projected[:, 0]
    bank["kinetic/stable"] = d
    bank["kinetic/stable_lad"] = lad(d[fit], delta, d)
    count = np.isfinite(early).sum(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = np.nanvar(early, axis=2, ddof=1)
    dof = np.maximum(0, count[fit] - 1)
    pooled = np.divide(
        np.nansum(var[fit] * dof, axis=0),
        dof.sum(0),
        out=np.zeros(2),
        where=dof.sum(0) > 0,
    )
    variance = np.where(np.isfinite(var), var, pooled) * np.pi / (2 * count)
    remaining = np.divide(
        q - stable[:, None],
        (1 - stable)[:, None],
        out=np.zeros_like(q),
        where=stable[:, None] < 1,
    )
    noise = ((4 * remaining**3) ** 2 * variance).sum(1)
    middle = np.median(d[fit])
    spread = (1.4826 * np.median(abs(d[fit] - middle))) ** 2
    between = max(0, spread - np.median(noise[fit]))
    reliability = np.divide(
        between, between + noise, out=np.zeros(len(d)), where=(between + noise) > 0
    )
    shrunk = middle + reliability * (d - middle)
    bank["kinetic/shrunk"] = shrunk
    bank[NOMINEE] = lad(shrunk[fit], delta, shrunk)
    return {k: np.clip(v, -1, 1) for k, v in bank.items()}, {
        "stable_multiplier": proportion,
        "signal_variance": float(between),
        "pooled_arm_variances": pooled.tolist(),
        "calibrators": int(fit.sum()),
        "median_held_reliability": float(np.median(reliability[~role])),
    }


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def arm_inputs(original, site):
    local = original / (site + "_local.npz")
    pep = original / "peptide/models" / (site + "_peptides.npz")
    with np.load(local) as z, np.load(pep) as p:
        if not np.array_equal(z["ids"], p["ids"]) or not np.array_equal(
            z["anchor"], p["anchor"]
        ):
            raise ValueError("Original peptide and measurement axes differ")
        if (
            np.isfinite(z["late_cal"][~z["anchor"]]).any()
            or np.isfinite(p["y"][~p["anchor"]]).any()
        ):
            raise ValueError("Late query in absolute predictor data")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            y = np.nanmedian(z["late_cal"], axis=1)
        if not np.allclose(p["y"], y, equal_nan=True) or not np.isfinite(p["X"]).all():
            raise ValueError("Original peptide design is invalid")
        return {
            "ids": z["ids"],
            "anchor": z["anchor"],
            "early": z["early"],
            "physical": z["physical"],
            "y": y,
            "X": p["X"],
            "source": {
                str(path.relative_to(original)): digest(path) for path in (local, pep)
            },
        }


def arm_reference(arm):
    # The same gene gets the same fold in both arms. Unmatched arm-specific local
    # calibrators remain available to independent absolute forecasts.
    y = arm["y"]
    fit = arm["anchor"] & np.isfinite(y)
    folds = gene_folds(arm["ids"], "paired-retention-F45", 4)
    x = arm["X"]
    pred = np.zeros(len(y))
    for fold in np.unique(folds[arm["anchor"]]):
        take = arm["anchor"] & (folds == fold)
        train = fit & (folds != fold)
        pred[take] = ridge(32).fit(x[train], y[train]).predict(x[take])
    pred[~arm["anchor"]] = ridge(32).fit(x[fit], y[fit]).predict(x[~arm["anchor"]])
    return np.clip(pred, 0, 1)


def prepare(root, site, *, arm_root=None, arm_sites=None):
    original = root.parent / ORIGINAL if arm_root is None else arm_root
    names = (site, SITES[site]) if arm_sites is None else arm_sites
    arms = [arm_inputs(original, s) for s in names]
    ids, role, i, j = pair_rows(*arms)
    late = np.column_stack([v["y"][k] for v, k in zip(arms, (i, j), strict=True)])
    early = np.stack([v["early"][k] for v, k in zip(arms, (i, j), strict=True)], axis=1)
    absolutes = np.column_stack(
        [arm_reference(v)[k] for v, k in zip(arms, (i, j), strict=True)]
    )
    a, b = arms[0]["X"][i], arms[1]["X"][j]
    x = np.column_stack([a, b, b - a, absolutes, absolutes[:, 1] - absolutes[:, 0]])
    save_npz(
        root / (site + "_features.npz"),
        {
            "ids": ids,
            "role": role,
            "late": late,
            "early": early,
            "x": x,
            "absolute_oof": absolutes,
            "reference_cultures": arms[0]["physical"],
            "perturbed_cultures": arms[1]["physical"],
        },
    )
    save_json(
        root / (site + "_source.json"),
        {
            "source": arms[0]["source"] | arms[1]["source"],
            "enrolled": len(ids),
            "held": int((~role).sum()),
            "paired_calibrators": int((role & np.isfinite(late).all(1)).sum()),
            "single_arm_calibrators": [int(np.isfinite(v["y"]).sum()) for v in arms],
        },
    )


def joint_classical(x, fit, role, d, baseline, early, late, ref):
    all_kinetics, settings = kinetic_bank(early, late, role)
    pred = {k: v[~role] for k, v in all_kinetics.items()}
    pred["absolute/ridge_difference"] = (ref[:, 1] - ref[:, 0])[~role]
    for mode, base in (("direct", np.zeros(len(d))), ("residual", baseline)):
        models = {
            **{f"ridge_{p}": ridge(p) for p in (1, 32, 256, 1024)},
            "knn": make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(n_neighbors=15, weights="distance"),
            ),
            "forest": ExtraTreesRegressor(
                n_estimators=96,
                min_samples_leaf=6,
                max_features=0.6,
                random_state=45,
                n_jobs=1,
            ),
            "boost": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=120,
                max_leaf_nodes=12,
                min_samples_leaf=14,
                l2_regularization=1,
                random_state=45,
            ),
        }
        for name, model in models.items():
            result = model.fit(x[fit], d[fit] - base[fit]).predict(x[~role])
            pred[mode + "/" + name] = np.clip(result + base[~role], -1, 1)
    return pred, settings


def issue(root, site, task, weight=None, *, source_root=None):
    original = root.parent / ORIGINAL if source_root is None else source_root
    if (root / "preseal.json").exists() or (original / "release.json").exists():
        raise ValueError("Paired prediction or receiving outcome already released")
    with np.load(root / (site + "_features.npz")) as source:
        ids, role, late, early, x = (
            source[k] for k in ("ids", "role", "late", "early", "x")
        )
        fit = role & np.isfinite(late).all(1)
        if np.isfinite(late[~role]).any():
            raise ValueError("A held label entered the paired experiment")
        d = late[:, 1] - late[:, 0]
        q = np.nanmedian(early, axis=2)
        baseline = q[:, 1] ** 4 - q[:, 0] ** 4
        if task == "classical":
            pred, settings = joint_classical(
                x, fit, role, d, baseline, early, late, source["absolute_oof"]
            )
            save_json(root / "models" / (site + "_kinetics.json"), settings)
        else:
            from repeat_turnover_sparse_predict import public

            pred = {}
            for mode, base in (("direct", np.zeros(len(d))), ("residual", baseline)):
                estimates = public(x[fit], d[fit] - base[fit], x[~role], task, weight)
                for k, v in estimates.items():
                    pred[mode + "/" + k] = np.clip(v + base[~role], -1, 1)
        names = sorted(pred)
        values = np.column_stack([pred[n] for n in names])
        if not np.isfinite(values).all():
            raise ValueError("Invalid signed estimate")
        save_npz(
            root / "models" / (site + "_" + task + ".npz"),
            {
                "ids": ids[~role],
                "anchors": ids[fit],
                "names": np.array(names),
                "values": values,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=SITES)
    cli.add_argument("task", choices=["prepare", *TASKS])
    cli.add_argument("--weights", type=Path)
    opt = cli.parse_args()
    if opt.task == "prepare":
        prepare(opt.root, opt.site)
    else:
        issue(opt.root, opt.site, opt.task, opt.weights)
