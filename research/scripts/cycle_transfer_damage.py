"""Estimate time to division from completed cycles and paired CDK2 and 53BP1 histories."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from cycle_transfer import AGES, NEW_AGES, OLD_AGES, HORIZONS, bootstrap, elapsed_at, onset, summarize
from lineage_clock import load, save
from mammary_clock_external import FILES, read_source, sha, window

MODES = ("age", "damage", "cdk", "both")
TRAIN_AGES = tuple(range(6, 31, 2))


def burden(signal, cadence, age):
    frame = age * cadence
    early = signal[: 2 * cadence + 1]
    if not np.isfinite(early).all():
        return None
    now, _ = window(signal, frame, frames_per_hour=cadence)
    return (float(np.max(early)), now) if now is not None else None


def read_foci(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        lines = list(csv.reader(file))
    first = next(i for i, row in enumerate(lines) if row and row[0] == "Cell")
    cells, reporters, features = lines[first : first + 3]
    return {
        ident: np.array([float(row[i]) if row[i] else np.nan for row in lines[first + 3 :]])
        for i, ident in enumerate(cells)
        if reporters[i] == "mCherry-BP1" and features[i] == "Foci #"
    }


def histories(raw, retinal, expected, extra_ages=()):
    by_age = []
    seen = set()
    cadence = 3 if retinal else 5
    for group, base in FILES.items():
        name = base.replace("mcf10_", "rpehtert_") if retinal else base
        if sha(raw / name) != expected[name]:
            raise ValueError("Unexpected Arora file")
        foci = read_foci(raw / name)
        for signal, cell in read_source(raw / name, group, retinal):
            if cell["fingerprint"] in seen:
                continue
            seen.add(cell["fingerprint"])
            crossing = onset(signal, cadence, 0.7)
            for age in sorted(set(AGES + TRAIN_AGES + extra_ages)):
                if age >= cell["end_hours"]:
                    continue
                level, _ = window(signal, age * cadence, frames_per_hour=cadence)
                prior, _ = window(signal, (age - 3) * cadence, frames_per_hour=cadence)
                measurements = burden(foci[cell["source_id"]], cadence, age)
                if level is None or prior is None or measurements is None:
                    continue
                early, now = measurements
                by_age.append(
                    dict(
                        id=cell["id"],
                        group=group,
                        age=age,
                        end=cell["end_hours"],
                        level=level,
                        prior=prior,
                        elapsed=elapsed_at(crossing, age),
                        early=early,
                        now=now,
                    )
                )
    return by_age


def features(rows, mode):
    age = np.asarray([r["age"] for r in rows], float)
    columns = [age, np.maximum(0.0, age - 14)]
    if mode in ("current", "history", "cdk", "both"):
        level = np.array([r["level"] for r in rows])
        columns.append(level)
        if mode != "current":
            columns.append(level - np.array([r["prior"] for r in rows]))
    if mode in ("onset", "cdk", "both"):
        columns.extend([[r["elapsed"] is not None for r in rows], [r["elapsed"] or 0.0 for r in rows]])
    if mode in ("damage", "both"):
        columns.extend([np.log1p([r["early"] for r in rows]), np.log1p([r["now"] for r in rows])])
    return np.column_stack(columns)


def solve_ridge(x, y, weights):
    center = np.average(x, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights)), 0.01)
    z = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = np.eye(z.shape[1]) * 0.1
    penalty[0, 0] = 0
    params = np.linalg.solve(z.T @ (weights[:, None] * z) + penalty, z.T @ (weights * y))
    return center, scale, params


def location(x, fitted):
    center, scale, beta = (np.asarray(fitted[key]) for key in ("center", "scale", "beta"))
    return beta[0] + (x - center) / scale @ beta[1:]


def fit_time(rows, mode):
    x = features(rows, mode)
    y = np.log([r["end"] - r["age"] for r in rows])
    ids, cell, multiplicity = np.unique([r["id"] for r in rows], return_inverse=True, return_counts=True)
    weights = 1 / multiplicity[cell]
    residuals = np.empty(len(rows))
    # Calibration errors must exclude every landmark from the held daughter.
    # This re-estimates the centering and scales for every training split.
    for idx in range(len(ids)):
        test = cell == idx
        center, scale, beta = solve_ridge(x[~test], y[~test], weights[~test])
        residuals[test] = y[test] - (beta[0] + (x[test] - center) / scale @ beta[1:])
    center, scale, beta = solve_ridge(x, y, weights)
    return dict(
        mode=mode,
        center=center.tolist(),
        scale=scale.tolist(),
        beta=beta.tolist(),
        residuals=residuals.tolist(),
        weights=weights.tolist(),
        calibration_cells=len(ids),
    )


def rank_cdf(residuals, weights, cut):
    order = np.argsort(residuals)
    mass = np.r_[0.0, np.cumsum(weights[order])]
    ix = np.searchsorted(residuals[order], cut, side="right")
    return (0.5 + mass[ix]) / (1.0 + mass[-1])


def predict_time(rows, fitted, horizons=HORIZONS):
    mu = location(features(rows, fitted["mode"]), fitted)
    return rank_cdf(
        np.array(fitted["residuals"]), np.array(fitted["weights"]), np.log(horizons)[None, :] - mu[:, None]
    )


def odds_adjust(age, direct, baseline):
    bounded = lambda p: logit(np.clip(p, 0.005, 0.995))
    return expit(bounded(age) + bounded(direct) - bounded(baseline))


def fit_reference(groups):
    fits = {}
    for tissue, rows in groups.items():
        train = [r for r in rows if r["age"] in TRAIN_AGES]
        subsets = {"all": train, **{g: [r for r in train if r["group"] != g] for g in FILES}}
        fits[tissue] = {key: {mode: fit_time(pool, mode) for mode in MODES} for key, pool in subsets.items()}
    return fits


def evaluate(groups, fits, reference):
    output = {}
    for tissue, cells in groups.items():
        opposite = "retinal" if tissue == "mammary" else "mammary"
        out = {}
        for label, ages in (("new", NEW_AGES), ("previous", OLD_AGES)):
            observations = [r for r in cells if r["age"] in ages]
            prediction = {
                "external_" + m: predict_time(observations, fit) for m, fit in fits[opposite]["all"].items()
            }
            for mode in MODES:
                p = np.empty((len(observations), len(HORIZONS)))
                for group in FILES:
                    test = [i for i, r in enumerate(observations) if r["group"] == group]
                    p[test] = predict_time([observations[i] for i in test], fits[tissue][group][mode])
                prediction["local_" + mode] = p
            out[label] = {}
            for j, h in enumerate(HORIZONS):
                old = reference["Arora"][tissue][label][str(h)]["rows"]
                base = {(r["id"], r["age"]): r["p"] for r in old}
                rows = []
                for i, r in enumerate(observations):
                    prior = base[r["id"], r["age"]]
                    estimates = {k: float(v[i, j]) for k, v in prediction.items()}
                    for mode in ("cdk", "both"):
                        estimates["external_adjusted_" + mode] = float(
                            odds_adjust(
                                prior["tissue_age"], estimates["external_" + mode], estimates["external_age"]
                            )
                        )
                    estimates.update(
                        {
                            k: prior[k]
                            for k in (
                                "local_other_groups_age",
                                "external_phase_age",
                                "Min_complete_neighbors",
                            )
                        }
                    )
                    if h == 6:
                        estimates["frozen_Min_velocity"] = prior["frozen_Min_velocity"]
                    rows.append(
                        dict(
                            id=r["id"],
                            group=r["group"],
                            age=r["age"],
                            event=bool(r["end"] <= r["age"] + h),
                            p=estimates,
                        )
                    )
                pairs = (
                    ("local_both", "local_cdk"),
                    ("external_both", "external_cdk"),
                    ("local_both", "local_other_groups_age"),
                    ("external_adjusted_both", "external_phase_age"),
                )
                out[label][str(h)] = dict(
                    n=len(rows),
                    scores=summarize(rows),
                    rows=rows,
                    paired={
                        candidate + "_over_" + competitor: bootstrap(rows, candidate, competitor)
                        for candidate, competitor in pairs
                    },
                )
        output[tissue] = out
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "results", "reference", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    groups = {}
    for tissue, prefix in (("mammary", ""), ("retinal", "retinal_")):
        prior = load(args.results / ("mammary_clock_external_" + prefix + "observed.json.gz"))
        groups[tissue] = histories(args.raw, tissue == "retinal", prior["source_sha256"])
    fits = fit_reference(groups)
    save(
        args.out,
        dict(
            reference_sha256=sha(args.reference),
            fits=fits,
            forecasts=evaluate(groups, fits, load(args.reference)),
        ),
    )
