"""Development on eligible calibration genes for forecasting treated old fraction from observed control."""

import argparse
import hashlib
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

STUDIES = {
    "cambridge": (
        "2026-12-07-repeat-turnover-cambridge-nagoya",
        "cambridge",
        "cambridge_gc7",
    ),
    "nagoya": ("2026-12-07-repeat-turnover-cambridge-nagoya", "nagoya", "nagoya_ko"),
    "swiss": (
        "2026-12-07-repeat-turnover-perturbation-external",
        "swiss_memory",
        "swiss_memory_active",
    ),
    "dundee": (
        "2026-12-07-repeat-turnover-perturbation-external",
        "dundee_vehicle",
        "dundee_oht",
    ),
}
NOMINEE = "calibrated_shrunken_rate"


def extract(control, treated):
    groups = []
    for z in (control, treated):
        ids = z["ids"].astype(str)
        anchor = z["anchor"]
        early = z["early"]
        late = z["late_cal"]
        if (
            len(set(ids)) != len(ids)
            or early.shape != late.shape
            or np.isfinite(late[~anchor]).any()
        ):
            raise ValueError("Ambiguous proteins or a noncalibration outcome")
        ok = anchor & np.isfinite(early).any(1) & np.isfinite(late).any(1)
        groups.append(
            {
                gene: (a, b)
                for gene, a, b in zip(ids[ok], early[ok], late[ok], strict=True)
            }
        )
    genes = sorted(set(groups[0]) & set(groups[1]))
    ctrl = np.array([groups[0][g][0] for g in genes])
    trt = np.array([groups[1][g][0] for g in genes])
    late_c = np.array([groups[0][g][1] for g in genes])
    late_t = np.array([groups[1][g][1] for g in genes])
    cal_values = [ctrl, trt, late_c, late_t]
    if any(
        (v[np.isfinite(v)] < 0).any() or (v[np.isfinite(v)] > 1).any()
        for v in cal_values
    ):
        raise ValueError("Nonphysical old fraction")
    return {
        "ids": np.array(genes),
        "control6": ctrl,
        "treated6": trt,
        "physical_control24": late_c,
        "control24": np.nanmedian(late_c, 1),
        "treated24": np.nanmedian(late_t, 1),
        "eligible_by_arm": np.array(list(map(len, groups))),
    }


def fit_rate(control, change, y, train):
    choices = []
    for scale in np.arange(0.0, 8.001, 0.25):
        pred = control * np.exp(scale * np.clip(change, -1, 1))
        offset = float(np.median(y[train] - pred[train]))
        pred = np.clip(pred + offset, 0, 1)
        choices.append(
            (float(np.mean(abs(pred[train] - y[train]))), scale, offset, pred)
        )
    _, b, offset, pred = min(choices, key=lambda item: item[0])
    return pred, [b, offset]


def forecast(z, train):
    a, b, u, y = z["control6"], z["treated6"], z["control24"], z["treated24"]
    qu = ~train
    ca, cb = np.nanmedian(a, 1), np.nanmedian(b, 1)
    d = np.log(np.clip(cb, 0.001, 1) / np.clip(ca, 0.001, 1))
    prior = np.median(d[train])
    centered = d - prior
    measures = []
    terms = []
    for arm in (a, b, z["physical_control24"]):
        count = np.isfinite(arm).sum(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            var = np.nanvar(np.log(np.clip(arm, 0.001, 1)), axis=1, ddof=1) / count
        usable = np.isfinite(var[train])
        fallback = np.median(var[train][usable]) if usable.any() else 0.0
        terms.append(np.where(np.isfinite(var), var, fallback))
        measures.extend(
            [
                arm,
                np.nanmedian(arm, 1)[:, None],
                np.nanmean(arm, 1)[:, None],
                count[:, None],
                terms[-1][:, None],
            ]
        )
    noise = terms[0] + terms[1]
    between = max(
        0.0,
        (1.4826 * np.median(np.abs(centered[train]))) ** 2 - np.median(noise[train]),
    )
    reliability = np.divide(
        between, between + noise, out=np.zeros_like(noise), where=(between + noise) > 0
    )
    effective = prior + reliability * centered
    raw = np.clip(u * np.exp(4 * np.clip(d, -1, 1)), 0, 1)
    shrunk = np.clip(u * np.exp(4 * np.clip(effective, -1, 1)), 0, 1)
    native, params = fit_rate(u, effective, y, train)
    plain, _ = fit_rate(u, d, y, train)
    models = {
        "late_control": u,
        "late_control_offset": u + np.median((y - u)[train]),
        "early_control_fourth_power": ca**4,
        "early_treated_fourth_power": cb**4,
        "rate": raw,
        "shrunken_rate": shrunk,
        "calibrated_rate": plain,
        NOMINEE: native,
        "median_treated": np.full(len(y), np.median(y[train])),
    }
    iso = IsotonicRegression(out_of_bounds="clip").fit(u[train], y[train])
    models["isotonic_control"] = iso.predict(u)
    x = np.column_stack(
        [*measures, d, effective, raw, shrunk, reliability, noise, u, ca**4, cb**4]
    )
    missing = ~np.isfinite(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x[train], 0)
    x = np.c_[np.where(missing, np.nan_to_num(med), x), missing]
    scaler = StandardScaler().fit(x[train])
    sx = scaler.transform(x)
    for mode in ("direct", "residual"):
        baseline = u if mode == "residual" else np.zeros(len(y))
        target = (y - baseline)[train]
        for name, est in [
            ("ridge1", Ridge(alpha=1)),
            ("ridge20", Ridge(alpha=20)),
            (
                "neighbors",
                KNeighborsRegressor(
                    n_neighbors=min(15, int(train.sum())), weights="distance"
                ),
            ),
            (
                "forest256",
                ExtraTreesRegressor(
                    n_estimators=256, min_samples_leaf=4, n_jobs=1, random_state=51
                ),
            ),
            (
                "forest768",
                ExtraTreesRegressor(
                    n_estimators=768, min_samples_leaf=8, n_jobs=1, random_state=51
                ),
            ),
            (
                "boost",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=120,
                    max_leaf_nodes=15,
                    min_samples_leaf=8,
                    l2_regularization=1,
                    random_state=51,
                ),
            ),
        ]:
            inputs = sx if name.startswith(("ridge", "neighbors")) else x
            pred = est.fit(inputs[train], target).predict(inputs[qu]) + baseline[qu]
            full = np.full(len(y), np.nan)
            full[qu] = pred
            models[mode + "/" + name] = full
    models["residual/forest_boost_mean"] = (
        models["residual/forest768"] + models["residual/boost"]
    ) / 2
    return {k: np.clip(v[qu], 0, 1) for k, v in models.items()}, [between, *params]


def run_models(z):
    folds = np.array(
        [
            int.from_bytes(
                hashlib.sha256(("control-late-development/" + g).encode()).digest()[:8],
                "big",
            )
            % 4
            for g in z["ids"]
        ]
    )
    output = {}
    fits = []
    for fold in range(4):
        train = folds != fold
        if min(train.sum(), (~train).sum()) < 3:
            raise ValueError("Insufficient calibration genes or empty fold")
        predictions, params = forecast(z, train)
        fits.append(params)
        for k, v in predictions.items():
            output.setdefault(k, np.full(len(folds), np.nan))[~train] = v
    names = sorted(output)
    values = np.column_stack([output[k] for k in names])
    if not np.isfinite(values).all():
        raise ValueError("Missing out-of-fold predictions")
    return {
        "ids": z["ids"],
        "names": np.array(names),
        "values": values,
        "fold": folds,
        "fits": np.asarray(fits),
    }


def summarize(z, pred, nominee=NOMINEE):
    if not np.array_equal(z["ids"], pred["ids"]):
        raise ValueError("Gene identity differs")
    y, u = z["treated24"], z["control24"]
    names = pred["names"].tolist()
    value = pred["values"]
    effect = y - u
    err = np.abs(value - y[:, None])
    i = names.index(nominee)
    baseline = names.index("late_control")
    comp = np.arange(len(names)) != i
    best = min(np.flatnonzero(comp), key=lambda j: err[:, j].mean())
    stats = {}
    for j, k in enumerate(names):
        delta = value[:, j] - u
        direction = (np.abs(delta) > 1e-12) & (np.abs(effect) > 1e-12)
        stats[k] = {
            "mae": float(err[:, j].mean()),
            "bias": float(np.mean(value[:, j] - y)),
            "effect_rho": float(spearmanr(delta, effect).statistic)
            if np.ptp(delta) > 1e-12
            else None,
            "direction_coverage": float(direction.mean()),
            "direction_accuracy": float(
                np.mean(np.sign(delta[direction]) == np.sign(effect[direction]))
            )
            if direction.any()
            else None,
        }
    rng = np.random.default_rng(20261257)
    margins = []
    against_reference = []
    for _ in range(64):
        weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=128)
        mae = weights @ err / len(y)
        margins.extend(np.min(mae[:, comp], axis=1) - mae[:, i])
        against_reference.extend(mae[:, baseline] - mae[:, i])
    return {
        "genes": len(y),
        "eligible_by_arm": z["eligible_by_arm"].tolist(),
        "observed_mean_effect": float(np.mean(effect)),
        "observed_median_effect": float(np.median(effect)),
        "fraction_positive_effect": float(np.mean(effect > 0)),
        "fraction_absolute_effect_at_least_0.05": float(np.mean(abs(effect) >= 0.05)),
        "best": names[best],
        "gain_vs_best": float(err[:, best].mean() - err[:, i].mean()),
        "reselected_lower_one_sided_98.75": float(np.quantile(margins, 0.0125)),
        "reselected_ci95": np.quantile(margins, [0.025, 0.975]).tolist(),
        "gain_vs_late_control_ci95": np.quantile(
            against_reference, [0.025, 0.975]
        ).tolist(),
        "fold_variance_multiplier_offset": pred["fits"].tolist()
        if "fits" in pred
        else None,
        "methods": stats,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", choices=("prepare", "fit", "score"))
    cli.add_argument("folder", type=Path, nargs="?")
    args = cli.parse_args()
    if args.scope == "fit":
        with np.load(io.BytesIO(sys.stdin.buffer.read())) as z:
            bank = run_models(z)
        stream = io.BytesIO()
        np.savez_compressed(stream, **bank)
        sys.stdout.buffer.write(stream.getvalue())
    elif args.scope == "prepare":
        root = args.folder
        root.mkdir(parents=True, exist_ok=True)
        for site, (study, ctrl, trt) in STUDIES.items():
            original = root.parents[1] / study
            with (
                np.load(original / f"{ctrl}_local.npz") as a,
                np.load(original / f"{trt}_local.npz") as b,
            ):
                fields = extract(a, b)
            np.savez_compressed(root / f"{site}_calibration.npz", **fields)
    else:
        out = {}
        for site in STUDIES:
            with (
                np.load(args.folder / f"{site}_calibration.npz") as z,
                np.load(args.folder / f"{site}_oof.npz") as f,
            ):
                out[site] = summarize(z, f)
        (args.folder / "calibration_results.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )
