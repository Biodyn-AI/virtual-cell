"""Test external CDK2 timing in held Min wells and a small reference calibration in Arora."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr

from cycle_transfer import (
    HORIZONS,
    NEW_AGES,
    OLD_AGES,
    arora,
    duration_risk,
    elapsed_at,
    library,
    nearest,
    phase_reference,
    preonset_risk,
    transfer_risk,
)
from cycle_transfer_damage import features, histories, predict_time, solve_ridge
from lineage_clock import load, save
from mammary_clock_external import FILES, sha

CAL_AGES = (8, 10, 14, 16, 20, 22, 26, 28)
CAL_H = (3, 5, 9)


def calibrate_logtime(local, prior, mass):
    """Combine the first two raw log-duration moments with fixed prior mass."""
    total = len(local) + mass
    if total == 0:
        raise ValueError("A local or prior completed duration is required")
    mu = (sum(local) + mass * np.mean(prior)) / total
    moment = (sum(local**2) + mass * np.mean(prior**2)) / total
    return float(mu), float(max(np.sqrt(max(0.0, moment - mu * mu)), 0.06))


def conditioned_lognormal(mu, sd, elapsed, horizons):
    # The log survival ratio remains stable past the longest source cycle.
    z0 = -np.inf if elapsed <= 0 else (np.log(elapsed) - mu) / sd
    z1 = (np.log(elapsed + np.asarray(horizons)) - mu) / sd
    return -np.expm1(np.minimum(0.0, log_ndtr(-z1) - log_ndtr(-z0)))


def calibration_draws(cells, held, size):
    rng = np.random.default_rng(28514656 + size)
    groups = {
        g: sorted([c for c in cells if c["group"] == g], key=lambda c: c["id"])
        for g in sorted(FILES)
        if g != held
    }
    return [
        [pool[int(i)] for pool in groups.values() for i in rng.choice(len(pool), size // 2, replace=False)]
        for _ in range(32)
    ]


def noncrossed(lib, age, h, key):
    grid = sorted(lib["ages"])
    return float(np.interp(age, grid, [preonset_risk(lib, a, h, key) for a in grid]))


def min_rows(cells, ages):
    rows = []
    for c in cells:
        for a in ages:
            pair = c["observations"].get(str(a))
            if pair is not None:
                rows.append(
                    dict(
                        id=c["id"],
                        group=c["group"],
                        age=a,
                        level=pair[0],
                        prior=pair[1],
                        elapsed=elapsed_at(c["crossings"]["0.7"], a),
                        end=c["end"],
                    )
                )
    return rows


def donor_fit(rows, mode="cdk"):
    x = features(rows, mode)
    y = np.log([r["end"] - r["age"] for r in rows])
    _, ids, counts = np.unique([r["id"] for r in rows], return_inverse=True, return_counts=True)
    weights = 1 / counts[ids]
    well = np.array([r["group"].split("_")[1] for r in rows])
    residual = np.empty(len(rows))
    for held in np.unique(well):
        subset = well != held
        cen, sc, coef = solve_ridge(x[subset], y[subset], weights[subset])
        residual[~subset] = y[~subset] - (coef[0] + (x[~subset] - cen) / sc @ coef[1:])
    cen, sc, coef = solve_ridge(x, y, weights)
    return dict(mode=mode, center=cen, scale=sc, beta=coef, residuals=residual, weights=weights)


def mean_brier(y, forecast):
    return np.mean((y - forecast) ** 2, axis=0).tolist()


def independent_min(frozen, arora_models):
    source = frozen["min_cells"]
    cornwell = np.array(frozen["cornwell"])
    wells = {}
    for held in ("1", "2", "3", "4"):
        donor = [c for c in source if c["group"].split("_")[1] != held]
        held_cells = [c for c in source if c["group"].split("_")[1] == held]
        rows = min_rows(held_cells, NEW_AGES)
        fitted = donor_fit(min_rows(donor, OLD_AGES))
        lib = library(donor)
        local = predict_time(rows, fitted)
        estimates = {k: predict_time(rows, groups["all"]["cdk"]) for k, groups in arora_models.items()}
        estimates["Arora_equal"] = 0.5 * (estimates["mammary"] + estimates["retinal"])
        estimates["local_AFT"] = local
        for method in ("local_age", "local_phase", "local_neighbors", "Cornwell_phase"):
            estimates[method] = []
        for r in rows:
            a, t = r["age"], r["elapsed"]
            estimates["local_age"].append([duration_risk(lib["ends"], a, h) for h in HORIZONS])
            estimates["local_phase"].append([transfer_risk(lib, a, h, "0.7", t) for h in HORIZONS])
            estimates["local_neighbors"].append([nearest(lib, a, h, r["level"]) for h in HORIZONS])
            estimates["Cornwell_phase"].append(
                [
                    phase_reference(cornwell, t, h) if t is not None else preonset_risk(lib, a, h, "0.7")
                    for h in HORIZONS
                ]
            )
        y = np.array([[r["end"] <= r["age"] + h for h in HORIZONS] for r in rows])
        wells[held] = dict(
            n=len(rows),
            cells=len({r["id"] for r in rows}),
            events=y.sum(0).tolist(),
            scores={k: mean_brier(y, np.asarray(v)) for k, v in estimates.items()},
        )
    return dict(
        wells=wells,
        mean={
            k: np.mean([w["scores"][k] for w in wells.values()], axis=0).tolist()
            for k in wells["1"]["scores"]
        },
    )


def subcal(cells, other, rows, frozen, opposite_fit):
    other_log = np.log(
        [c["end"] - c["crossings"]["0.7"][0] for c in other if c["crossings"]["0.7"] is not None]
    )
    min_lib = library(frozen["min_cells"])
    phase = np.array(frozen["cornwell"])
    result = {}
    for size in (4, 8):
        held_groups = {}
        for group in FILES:
            receivers = [r for r in rows if r["group"] == group and r["age"] in CAL_AGES]
            reference = [c for c in cells if c["group"] != group]
            all_phase = [
                c["end"] - c["crossings"]["0.7"][0] for c in reference if c["crossings"]["0.7"] is not None
            ]
            y = np.array([[r["end"] <= r["age"] + h for h in CAL_H] for r in receivers])
            aft = predict_time(receivers, opposite_fit, CAL_H)
            predictions = defaultdict(list)
            constant = []
            for i, r in enumerate(receivers):
                t = r["elapsed"]
                prior = [noncrossed(min_lib, r["age"], h, "0.7") for h in CAL_H]
                if t is not None:
                    c = np.array([phase_reference(phase, t, h) for h in CAL_H])
                    m = np.array([duration_risk(min_lib["phase"]["0.7"], t, h) for h in CAL_H])
                    local = [duration_risk(all_phase, t, h) for h in CAL_H]
                else:
                    c = m = np.array(prior)
                    local = prior
                constant.append((prior, local, (c + m + aft[i]) / 3.0))
            for sample in calibration_draws(cells, group, size):
                local_log = np.log(
                    [c["end"] - c["crossings"]["0.7"][0] for c in sample if c["crossings"]["0.7"] is not None]
                )
                source_mu, source_sd = calibrate_logtime(np.array([]), other_log, 4)
                mixed_mu, mixed_sd = calibrate_logtime(local_log, other_log, 4)
                local_mu, local_sd = (
                    calibrate_logtime(local_log, other_log, 0) if len(local_log) else (source_mu, source_sd)
                )
                these = defaultdict(list)
                for r, (fallback, full, blend) in zip(receivers, constant):
                    a, t = r["age"], r["elapsed"]
                    for label, (mu, sd) in (
                        ("prior", (source_mu, source_sd)),
                        ("local", (local_mu, local_sd)),
                        ("shrink", (mixed_mu, mixed_sd)),
                    ):
                        these[label].append(
                            fallback if t is None else conditioned_lognormal(mu, sd, t, CAL_H)
                        )
                    these["local_age"].append(
                        [duration_risk([c["end"] for c in sample], a, h) for h in CAL_H]
                    )
                    these["all_other_group_phase"].append(full)
                    these["fully_external_blend"].append(blend)
                for k, v in these.items():
                    predictions[k].append(mean_brier(y, np.asarray(v)))
            held_groups[group] = dict(
                n=len(y),
                events=y.sum(0).tolist(),
                scores={k: np.mean(err, axis=0).tolist() for k, err in predictions.items()},
            )
        counts = [g["n"] for g in held_groups.values()]
        result[str(size)] = dict(
            groups=held_groups,
            n=sum(counts),
            scores={
                k: np.average([g["scores"][k] for g in held_groups.values()], axis=0, weights=counts).tolist()
                for k in held_groups["inc"]["scores"]
            },
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "results", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    frozen = load(a.results / "cycle_transfer_frozen.json.gz")
    fits = load(a.results / "cycle_transfer_damage_scores.json.gz")["fits"]
    cells, observed = {}, {}
    for g, prefix in (("mammary", ""), ("retinal", "retinal_")):
        sha_map = load(a.results / f"mammary_clock_external_{prefix}observed.json.gz")["source_sha256"]
        cells[g] = arora(a.raw, g == "retinal", sha_map)
        observed[g] = histories(a.raw, g == "retinal", sha_map, extra_ages=CAL_AGES)
    output = {"Min": independent_min(frozen, fits)}
    for g, other in (("retinal", "mammary"), ("mammary", "retinal")):
        output[g] = subcal(cells[g], cells[other], observed[g], frozen, fits[other]["all"]["cdk"])
    output["inputs"] = {
        n: sha(a.results / n)
        for n in ("cycle_transfer_frozen.json.gz", "cycle_transfer_damage_scores.json.gz")
    }
    save(a.out, output)
