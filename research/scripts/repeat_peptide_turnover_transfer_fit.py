"""Issue the fixed peptide-transfer nominee and equally informed local competitors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_peptide_turnover_transfer_data import SITES, SOURCE
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

NOMINEE = "nominee/half_prior_half_full"
PUBLIC = ("tabicl", "tabdpt", "kumo_small", "kumo_medium", "kumo_large")
TASKS = ("classical", *PUBLIC)
COMPONENTS = ("focused_ridge_8", "full_ridge_32", "extra_trees", "hist_absolute")


def local_rows(source):
    ids, anchor, y = (source[k] for k in ("ids", "anchor", "y"))
    if len(set(ids)) != len(ids) or np.any(np.isfinite(y[~anchor])):
        raise ValueError("Held 24-hour gene data leaked into peptide calibration")
    return np.flatnonzero(anchor & np.isfinite(y)), np.flatnonzero(~anchor)


def scaled_fit(model, x, q, y):
    norm = StandardScaler().fit(x)
    return np.clip(model.fit(norm.transform(x), y).predict(norm.transform(q)), 0, 1)


def linear_bank(x, q, fx, fq, y):
    pred = {}
    for k in (1, 8, 32, 128, 512):
        pred["full_ridge_" + str(k)] = scaled_fit(Ridge(alpha=k), x, q, y)
    for name, cols in {
        "focused": (0, 1, 2, 3),
        "time_only": (0, 1),
        "time_peptide": (0, 1, 2),
        "time_gene": (0, 1, 3),
        "history_only": (2, 3),
    }.items():
        pred[name + "_ridge_8"] = scaled_fit(
            Ridge(alpha=8), fx[:, cols], fq[:, cols], y
        )
    for weight in (0.25, 0.5, 0.75):
        value = weight * pred["focused_ridge_8"] + (1 - weight) * pred["full_ridge_32"]
        key = NOMINEE if weight == 0.5 else "blend/focused_" + str(weight)
        pred[key] = value
    return pred


def tree_bank(x, q, y, all_models):
    models = {
        "extra_trees": ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=4, random_state=33, n_jobs=1
        ),
        "hist_absolute": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=100,
            max_leaf_nodes=12,
            min_samples_leaf=12,
            random_state=33,
        ),
    }
    if all_models:
        models["random_forest"] = RandomForestRegressor(
            n_estimators=160,
            min_samples_leaf=5,
            max_features=0.65,
            random_state=33,
            n_jobs=1,
        )
        models["hist_squared"] = HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=12, min_samples_leaf=12, random_state=33
        )
    return {
        key: np.clip(model.fit(x, y).predict(q), 0, 1) for key, model in models.items()
    }


def stack_fit(y, oof):
    k = oof.shape[1]
    initial = np.full(k, 1 / k)

    # A shallow penalty keeps near-equivalent small-calibration stacks stable.
    def objective(w):
        return np.mean(np.abs(oof @ w - y)) + 0.0002 * np.sum((w - initial) ** 2)

    res = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    return res.x if res.success else initial


def classical(z, tr, qu):
    x, focus, y = z["X"], z["focus"], z["y"]
    pred = linear_bank(x[tr], x[qu], focus[tr], focus[qu], y[tr])
    pred.update(tree_bank(x[tr], x[qu], y[tr], True))
    pred["constant_median"] = np.full(len(qu), np.median(y[tr]))
    pred["constant_mean"] = np.full(len(qu), np.mean(y[tr]))
    for j, key in enumerate(
        (
            "early_fraction",
            "single_exponential",
            "archive_same_peptide",
            "archive_same_gene",
        )
    ):
        pred[key] = focus[qu, j]
        pred[key + "/isotonic"] = (
            IsotonicRegression(out_of_bounds="clip")
            .fit(focus[tr, j], y[tr])
            .predict(focus[qu, j])
        )
    grid = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 8])
    q = z["q"]
    offsets = np.median(y[tr, None] - q[tr, None] ** grid, axis=0)
    err = np.mean(
        np.abs(np.clip(q[tr, None] ** grid + offsets, 0, 1) - y[tr, None]), axis=0
    )
    idx = int(np.argmin(err))
    pred["calibrated_power_offset"] = np.clip(q[qu] ** grid[idx] + offsets[idx], 0, 1)
    pred["focused_huber"] = scaled_fit(
        HuberRegressor(alpha=1, max_iter=400), focus[tr], focus[qu], y[tr]
    )
    pred["peptide_matrix_ridge32"] = scaled_fit(
        Ridge(alpha=32), z["peptide_X"][tr], z["peptide_X"][qu], y[tr]
    )
    for n in (3, 15, 45):
        pred["neighbors_" + str(n)] = scaled_fit(
            KNeighborsRegressor(n_neighbors=min(n, len(tr)), weights="distance"),
            x[tr],
            x[qu],
            y[tr],
        )
    for i, name in enumerate(z["measures"]):
        if not name.startswith("ptp_"):
            continue
        raw = z["measured"][:, i]
        value = np.where(np.isfinite(raw), raw, np.nanmedian(raw[tr]))
        pred[str(name)] = value[qu]
        pred[str(name) + "/local_affine"] = scaled_fit(
            Ridge(1), value[tr, None], value[qu, None], y[tr]
        )
        pred[str(name) + "/local_time_affine"] = scaled_fit(
            Ridge(8),
            np.c_[focus[tr, :2], value[tr]],
            np.c_[focus[qu, :2], value[qu]],
            y[tr],
        )
    # Whole canonical genes are the folds. No calibration labels used in an
    # out-of-fold component are available to score that same sample.
    folds = np.array(
        [
            int.from_bytes(hashlib.sha256(("F33/" + s).encode()).digest()[:8], "big")
            % 4
            for s in z["ids"][tr]
        ]
    )
    oof = np.full((len(tr), len(COMPONENTS)), np.nan)
    for k in range(4):
        t = tr[folds != k]
        v = tr[folds == k]
        current = linear_bank(x[t], x[v], focus[t], focus[v], y[t]) | tree_bank(
            x[t], x[v], y[t], False
        )
        oof[folds == k] = np.column_stack([current[s] for s in COMPONENTS])
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete independent stack features")
    weights = stack_fit(y[tr], oof)
    ensemble = np.column_stack([pred[s] for s in COMPONENTS])
    pred["stack/absolute_error"] = ensemble @ weights
    pred["stack/equal"] = ensemble.mean(1)
    return pred


def issue(root, site, task, weight, host=None, *, source_root=None):
    original = root.parent / SOURCE if source_root is None else source_root
    if (original / "release.json").is_file():
        raise ValueError("Original outcomes have been released")
    p = root / "models" / (site + "_peptides.npz")
    rec = json.loads(p.with_suffix(".json").read_text())
    if rec["matrix_sha256"] != digest(p):
        raise ValueError("Frozen peptide budget changed")
    with np.load(p) as z:
        tr, qu = local_rows(z)
        ids = z["ids"][qu]
        anchors = z["ids"][tr]
        if task == "classical":
            if host:
                from repeat_peptide_turnover_transfer_remote import run

                output = run(z, host)
            else:
                output = classical(z, tr, qu)
        else:
            from repeat_turnover_sparse_predict import public

            output = {}
            for mode in ("direct", "residual"):
                observed = z["y"][tr].copy()
                offset = np.zeros(len(qu))
                if mode == "residual":
                    observed -= z["focus"][tr, 1]
                    offset = z["focus"][qu, 1]
                maps = public(z["X"][tr], observed, z["X"][qu], task, weight)
                for name, val in maps.items():
                    output[mode + "/" + name] = np.clip(np.asarray(val) + offset, 0, 1)
    names = sorted(output)
    values = np.column_stack([output[s] for s in names])
    if not np.isfinite(values).all() or np.any((values < -1e-8) | (values > 1 + 1e-8)):
        raise ValueError("Incomplete peptide predictor")
    out = root / "models" / (site + "_" + task + ".npz")
    save_npz(
        out,
        {
            "ids": ids,
            "anchors": anchors,
            "names": np.array(names),
            "values": np.clip(values, 0, 1),
        },
    )
    if (original / "release.json").exists():
        raise ValueError("Original outcomes were released during fit")
    save_json(
        out.with_suffix(".json"),
        {
            "holdout_closed": True,
            "execution": host or "local",
            "methods": len(names),
            "panel_sha256": digest(p),
            "forecast_sha256": digest(out),
            "source_sha256": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=SITES)
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--host")
    args = cli.parse_args()
    issue(args.root, args.site, args.task, args.weights, args.host)
