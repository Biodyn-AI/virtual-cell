"""Transfer native RB forecasts to Cornwell's post-restriction-point MCF10A daughters."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from lineage_clock import load, save
from lfct_growth_model import araujo_cycles, stage_hazard
from rb_lineage_division import coefficients, signal_at
from rb_independent_native import ARMS

CLOCKS = (0, 6, 12, 18)
SHEETS = ("DMSO", "Mit. removal", "MEKi", "CDK4_6i")
SOURCE = "41586_2023_6274_MOESM16_ESM.xlsx"
SOURCE_SHA = "617b163b63e5acd37ca5da2f55c8f5b9f8e16e17d3be285aca4ebd327055e301"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def landmarks(arm, ident, birth, mitosis, exit_time, times, track):
    if birth is None or not -12 <= birth <= 0:
        return []
    if mitosis is not None and mitosis <= birth:
        raise ValueError("Invalid order of recorded mitoses")

    def visible(t):
        values = track[np.isclose(times, t, rtol=0, atol=1.0e-6)]
        return bool(len(values) == 1 and np.isfinite(values[0]) and values[0] > 0)

    rows = []
    for hour in CLOCKS:
        age = round(hour - birth, 1)
        if (
            not 6 <= age <= 30
            or (mitosis is not None and mitosis <= hour)
            or not visible(hour)
        ):
            continue
        event = mitosis is not None and hour < mitosis <= hour + 6
        resolved = (
            event or visible(hour + 6) or (mitosis is not None and mitosis > hour + 6)
        )
        rows.append(
            {
                "id": ident,
                "arm": arm,
                "hour": hour,
                "age": age,
                "event": event,
                "resolved": resolved,
                "g2_exit_by_landmark": exit_time is not None and exit_time <= hour,
            }
        )
    return rows


def observe(workbook):
    from openpyxl import load_workbook

    if digest(workbook) != SOURCE_SHA:
        raise ValueError("Unrecognized Cornwell source workbook")
    book = load_workbook(workbook, read_only=True, data_only=True)
    samples, counts = {}, {}

    def number(x):
        return float(x) if isinstance(x, (int, float)) and np.isfinite(x) else None

    try:
        for arm, sheet in zip(ARMS, SHEETS):
            rows = iter(book[f"ED Fig. 3a CDK2 ({sheet})"].values)
            header = next(r for r in rows if r[0] == "Time relative to treatment (hrs)")
            times = np.asarray(header[1:208], dtype=float)
            if (
                not np.allclose(times, np.arange(-60, 147) / 5)
                or header[209].strip() != "Time of 1st mitosis"
                or header[210].strip() != "Time of 2nd mitosis"
            ):
                raise ValueError("Unexpected recorded time or event columns")
            observed = []
            stats = Counter()
            seen = set()
            for r in rows:
                if not isinstance(r[0], int):
                    continue
                stats["source_rows"] += 1
                signature = tuple(r[1:208]) + tuple(r[209:212])
                if signature in seen:
                    stats["exact_duplicate_rows"] += 1
                    continue
                seen.add(signature)
                birth, mitosis, exit_time = map(number, r[209:212])
                stats["known_pretreatment_birth"] += int(
                    birth is not None and -12 <= birth <= 0
                )
                signal = np.array(r[1:208], dtype=float)
                observed.extend(
                    landmarks(arm, r[0], birth, mitosis, exit_time, times, signal)
                )
            if not observed:
                raise ValueError(f"No eligible decisions in {arm}")
            samples[arm], counts[arm] = observed, dict(stats)
    finally:
        book.close()
    return {"observations": samples, "enrollment": counts, "source_sha256": SOURCE_SHA}


def exposure(native, arm, times, delayed=True):
    tau = np.array(native["hours"])
    ratio = (
        np.array(native["arms"][arm]["pRB_fraction"])
        / native["arms"]["DMSO"]["pRB_fraction"]
    )
    if np.any(ratio <= 0) or abs(ratio[0] - 1) > 1.0e-6:
        raise ValueError("Invalid native comparison before treatment")
    return signal_at(tau, np.clip(np.log2(ratio), -8, 8), times, delayed)


def design(rows, native, model):
    age = np.array([r["age"] for r in rows])
    hour = np.array([r["hour"] for r in rows])
    arms = np.array([r["arm"] for r in rows])
    columns = [
        np.ones(len(rows)),
        age / 12,
        np.maximum(age - 12, 0) / 12,
        np.maximum(age - 24, 0) / 12,
    ]
    if model != "age":
        columns.append(hour / 24)
    if model not in ("age", "age_time"):
        columns.append((arms != "DMSO").astype(float))
    if model in ("RB", "RB_now", "generic"):
        response = np.zeros(len(rows))
        for arm in np.unique(arms):
            mask = arms == arm
            if model == "generic":
                # Same externally fixed lag as the RB model. This threshold
                # comparator gives every intervention the same residual effect.
                response[mask] = (
                    -np.log2(100)
                    * np.clip((hour[mask] - 10) / 5, 0, 1)
                    * (arm != "DMSO")
                )
            else:
                response[mask] = exposure(native, arm, hour[mask], model != "RB_now")
        columns.append(response)
    return np.column_stack(columns)


def weights(rows):
    groups = [(r["arm"], r["hour"]) for r in rows]
    totals = Counter(groups)
    return np.array([len(groups) / (len(totals) * totals[k]) for k in groups])


def fit(rows, native, model):
    y = np.array([r["event"] for r in rows], dtype=float)
    return coefficients(
        design(rows, native, model),
        y,
        weights(rows),
        model in ("generic", "RB", "RB_now"),
    )


def matched(donors, grid):
    # Aggregate identical age and time combinations before Gaussian smoothing.
    compact = {}
    for r, w in zip(donors, weights(donors)):
        key = (r["age"], r["hour"])
        count, events = compact.get(key, (0.0, 0.0))
        compact[key] = (count + w, events + w * r["event"])
    features = np.array(list(compact))
    counts, events = np.array(list(compact.values())).T
    avg = events.sum() / counts.sum()
    dest = np.array([[r["age"], r["hour"]] for r in grid])
    kernel = np.exp(
        -0.5 * (((dest[:, None, :] - features[None, :, :]) / 3) ** 2).sum(axis=2)
    )
    return (kernel @ events + 2 * avg) / (kernel @ counts + 2)


def forecasts(native, egf, hgf, observed=None):
    age_beta = np.mean(
        [next(iter(a["folds"].values()))["fitted"]["age"] for a in (egf, hgf)], axis=0
    )
    rb_slope = np.mean(
        [
            next(iter(a["folds"].values()))["fitted"]["RB_delayed"][-1]
            for a in (egf, hgf)
        ]
    )
    if rb_slope < 0:
        raise ValueError("External RB slope should be nonnegative")
    fitted = {}
    curves = {}
    for arm in ARMS:
        grid = [
            {"arm": arm, "hour": h, "age": j / 5}
            for h in CLOCKS
            for j in range(30, 151)
        ]
        ext_eta = design(grid, native, "age") @ age_beta
        adjustments = {
            name: design(grid, native, model)[:, -1] * rb_slope
            for name, model in (
                ("RB", "RB"),
                ("RB_now", "RB_now"),
                ("generic", "generic"),
            )
        }
        methods = {
            "external_age": expit(ext_eta),
            "stage": stage_hazard(
                araujo_cycles(), np.array([r["age"] for r in grid]), 6, True
            ),
        }
        for name, adj in adjustments.items():
            methods["external_" + name] = expit(ext_eta + adj)
        if observed is not None and arm != "DMSO":
            ctrl = observed["DMSO"]
            ctrlfit = fit(ctrl, native, "age_time")
            ctrl_eta = design(grid, native, "age_time") @ ctrlfit
            methods["vehicle_age_time"] = expit(ctrl_eta)
            for name, adj in adjustments.items():
                methods["vehicle_" + name] = expit(ctrl_eta + adj)
            donors = [r for k, g in observed.items() if k != arm for r in g]
            trained = {}
            for key in (
                "age",
                "age_time",
                "age_time_perturbation",
                "RB",
                "RB_now",
                "generic",
            ):
                trained[key] = fit(donors, native, key)
                methods["held_" + key] = expit(design(grid, native, key) @ trained[key])
            empirical = [r for r in donors if r["arm"] != "DMSO"]
            methods["held_matched"] = matched(empirical, grid)
            fitted[arm] = {
                "donor_conditions": [k for k in observed if k != arm],
                "coefficients": trained,
                "vehicle_age_time": ctrlfit,
            }
        curves[arm] = {
            name: np.asarray(v).reshape(len(CLOCKS), 121).tolist()
            for name, v in methods.items()
        }
    return {
        "probabilities": curves,
        "transferred_age_coefficients": age_beta.tolist(),
        "transferred_RB_slope": float(rb_slope),
        "fitted_receiving_conditions": fitted,
    }


def resolve(values, group):
    return np.array(
        [values[CLOCKS.index(r["hour"])][int(round(r["age"] * 5)) - 30] for r in group]
    )


def assess(records, frozen):
    output = {}
    for arm, group in records.items():
        y = np.array([r["event"] for r in group], dtype=bool)
        hour = np.array([r["hour"] for r in group])
        resolved = np.array([r["resolved"] for r in group])
        methods = {}
        for name, v in frozen["probabilities"][arm].items():
            pred = resolve(v, group)
            scores = {}
            for h in CLOCKS:
                mask = hour == h
                target, p = y[mask], pred[mask]
                n1 = target.sum()
                n0 = len(target) - n1
                area = (
                    float((rankdata(p)[target].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
                    if n1 and n0
                    else None
                )
                complete = mask & resolved
                scores[h] = {
                    "brier": float(np.mean((p - target) ** 2)),
                    "bias": float(np.mean(p - target)),
                    "auc": area,
                    "complete_brier": (
                        float(np.mean((pred[complete] - y[complete]) ** 2))
                        if complete.any()
                        else None
                    ),
                }
            methods[name] = {
                "by_hour": scores,
                "mean_absolute_clock_bias": float(
                    np.mean([abs(r["bias"]) for r in scores.values()])
                ),
                **{
                    k: float(
                        np.mean([r[k] for r in scores.values() if r[k] is not None])
                    )
                    for k in ("brier", "bias", "auc", "complete_brier")
                    if any(r[k] is not None for r in scores.values())
                },
            }
        output[arm] = {
            "methods": methods,
            "daughters": len({r["id"] for r in group}),
            "visits": len(group),
            "events": int(y.sum()),
            "unresolved": int(np.sum(~resolved)),
            "by_hour": {
                h: {
                    "visits": int((hour == h).sum()),
                    "events": int(y[hour == h].sum()),
                    "resolved": int(resolved[hour == h].sum()),
                }
                for h in CLOCKS
            },
        }
    names = set.intersection(*(set(output[a]["methods"]) for a in ARMS[1:]))
    combined = {
        k: float(np.mean([output[a]["methods"][k]["brier"] for a in ARMS[1:]]))
        for k in sorted(names)
    }
    all_names = set.intersection(*(set(output[a]["methods"]) for a in ARMS))
    all_arms = {
        k: float(np.mean([output[a]["methods"][k]["brier"] for a in ARMS]))
        for k in sorted(all_names)
    }
    return {
        "conditions": output,
        "three_perturbation_mean_brier": combined,
        "four_arm_mean_brier": all_arms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, arguments in (
        ("observe", ("workbook",)),
        ("freeze", ("native", "egf", "hgf")),
        ("score", ("observed", "frozen")),
    ):
        form = sub.add_parser(mode)
        for name in (*arguments, "output"):
            form.add_argument(name, type=Path)
        if mode == "freeze":
            form.add_argument("--observed", type=Path)
        if mode == "score":
            form.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.mode == "observe":
        outcome = observe(args.workbook)
    elif args.mode == "freeze":
        available = load(args.observed)["observations"] if args.observed else None
        outcome = forecasts(
            load(args.native), load(args.egf), load(args.hgf), available
        )
        outcome["source_sha256"] = {
            q.name: digest(q) for q in (args.native, args.egf, args.hgf)
        }
        if args.observed:
            outcome["observed_sha256"] = digest(args.observed)
    else:
        if digest(args.frozen) != args.sha256:
            raise ValueError("Frozen division forecasts changed")
        locked = load(args.frozen)
        if "observed_sha256" in locked and locked["observed_sha256"] != digest(
            args.observed
        ):
            raise ValueError("Training observation ledger changed")
        outcome = assess(load(args.observed)["observations"], locked)
        outcome.update(frozen_sha256=args.sha256, observed_sha256=digest(args.observed))
    save(args.output, outcome)
