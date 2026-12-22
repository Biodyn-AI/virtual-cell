"""Transport frozen Min forecasts to Cornwell and calibrate using independent treatment arms."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from daughter_competing_hazards import predict as competing
from daughter_fates import HORIZONS, joint
from daughter_ordered_forecast import ordered
from daughter_reporter_history import eligible, neighbors, probabilities as historical_probabilities
from daughter_reporter_source import ARMS, SOURCE_SHA, TRAIN_HOURS
from lineage_clock import load, save
from min_visible_calibration import track_array
from min_visible_model import measure, probabilities
from rb_independent_division import digest
from visible_division_transfer_source import TEST

PINS = {
    "daughter_fates_frozen.json.gz": "c4801e4dd2863ec5110089ea4b4c6323957b898ee373c2687177ffe1eaeee6d9",
    "daughter_competing_hazards_frozen.json.gz": "46ce9d5613c8128f7df8ddd793a2e9a33259af93e44a60394e27bf85449f41ce",
    "min_visible_frozen.json.gz": "1d64683aeeaec92f9d438460005f3587d8b030eb3ab00717067ae9ca7d3e1cd6",
    "daughter_reporter_history_frozen.json.gz": "f1bce87ee3b5f275f75fb963e74c10ace68e9f5309ded284395298ba6bd2e13f",
}
MIN_METHODS = ("age", "tracking", "availability", "level", "history", "binned_history")
PAIRS = (
    ("min_history", "min_tracking"),
    ("min_history", "min_level"),
    ("min_history", "other_history"),
    ("adjusted_history", "min_history"),
    ("adjusted_history", "other_history"),
    ("adjusted_history", "other_DHB_neighbors"),
    ("adjusted_history", "other_paired_neighbors"),
    ("joint_paired_blend", "adjusted_history"),
    ("joint_paired_blend", "min_history"),
    ("joint_paired_blend", "earlier_Min_history"),
    ("joint_paired_blend", "other_paired_neighbors"),
)


def min_forecasts(rows, hour, models, offset=0, continuous=False):
    clock = hour + 12 + offset
    if not 6 <= clock <= 42:
        raise ValueError("Imaging clock outside the Min training support")
    tracks = [
        dict(
            id=r["id"],
            age_hours=r["age"],
            observed_hours=r["age"],
            segment_hours=r["age"] if continuous else r["segment"],
            cdk2=r["cdk2"],
            prior_cdk2=r["prior_cdk2"],
        )
        for r in rows
    ]
    x = track_array(tracks, clock)
    # Per-field anchoring is not identifiable in these selected, pooled rows.
    estimates = [probabilities(x, clock, model) for model in models.values()]
    return {"min_" + m: np.mean([p[m] for p in estimates], axis=0) for m in MIN_METHODS}


def four_fates(rows, donors, models):
    """Apply the published four-outcome models, retaining the six-hour division marginal."""
    forecasts = {}
    horizon = HORIZONS.index(6)
    for suffix, mode in (
        ("cdk", "velocity"),
        ("paired", "paired_velocity"),
        ("lagged", "lagged_phase_velocity"),
    ):
        direct, hazard = competing(rows, mode, models[mode])
        empirical = joint(donors, rows, mode)[:, horizon, 1]
        projected = ordered(direct)[:, horizon, 1]
        for name, values in (
            ("direct", direct[:, horizon, 1]),
            ("hazard", hazard[:, horizon, 1]),
            ("neighbors", empirical),
            ("projected", projected),
            ("blend", (empirical + projected) / 2),
        ):
            forecasts[f"joint_{suffix}_{name}"] = values
    return forecasts


def select_donors(panels, held):
    return {arm: visits for arm, visits in panels.items() if arm != held and arm != "DMSO"}


def donor_offsets(panels):
    output = []
    for h in TRAIN_HOURS:
        donor = [visits[h] for visits in panels.values()]
        logits = [logit(np.clip(p, 1e-10, 1 - 1e-10)) for p, _ in donor]
        target = np.mean([np.mean(y) for _, y in donor])
        output.append(
            float(
                brentq(lambda shift: np.mean([expit(z + shift).mean() for z in logits]) - target, -40.0, 40.0)
            )
        )
    return output


def paired_gain(rows, candidate, reference):
    """Resample daughters once per draw, retaining paired decisions at every clock."""
    ids, cell = np.unique([r["id"] for r in rows], return_inverse=True)
    hours = np.array([r["hour"] for r in rows])
    y = np.asarray([r["y"] for r in rows], float)
    loss = (np.column_stack([reference, candidate]) - y[:, None]) ** 2
    sums = np.zeros((len(ids), len(TEST)))
    counts = np.zeros_like(sums)
    for j, h in enumerate(TEST):
        mask = hours == h
        np.add.at(sums[:, j], cell[mask], (loss[:, 0] - loss[:, 1])[mask])
        np.add.at(counts[:, j], cell[mask], 1)
    rng = np.random.default_rng(41052026)
    samples = []
    for _ in range(20):
        draw = rng.integers(0, len(ids), size=(50, len(ids)))
        samples.extend(np.mean(sums[draw].sum(1) / counts[draw].sum(1), axis=1))
    return dict(
        gain=float(np.mean(sums.sum(0) / counts.sum(0))),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def summarize(rows, forecasts):
    y = np.array([r["y"] for r in rows], bool)
    hours = np.array([r["hour"] for r in rows])
    output = {}
    for subset in ("all", "resolved", "exact"):
        use = np.ones(len(rows), bool) if subset == "all" else np.array([r[subset] for r in rows])
        slices = {}
        for clock in TEST:
            take = (hours == clock) & use
            slices[str(clock)] = dict(
                n=int(take.sum()),
                events=int(y[take].sum()),
                metrics={m: measure(y[take], p[take]) for m, p in forecasts.items()},
            )
        output[subset] = dict(
            n=int(use.sum()),
            cells=len({r["id"] for r, k in zip(rows, use) if k}),
            events=int(y[use].sum()),
            rate=float(np.mean([v["events"] / v["n"] for v in slices.values()])),
            means={
                m: {
                    key: float(np.mean([v["metrics"][m][key] for v in slices.values()]))
                    for key in ("brier", "auc", "predicted")
                }
                for m in forecasts
            },
            clocks=slices,
        )
    output["paired"] = {
        m + "_over_" + ref: paired_gain(rows, forecasts[m], forecasts[ref]) for m, ref in PAIRS
    }
    return output


def score(path, folder):
    if {name: digest(folder / name) for name in PINS} != PINS:
        raise ValueError("Frozen source models changed")
    source = load(path)
    if source["raw_sha256"] != SOURCE_SHA:
        raise ValueError("Source provenance changed")
    min_models = load(folder / "min_visible_frozen.json.gz")
    previous = load(folder / "daughter_reporter_history_frozen.json.gz")
    bank = load(folder / "daughter_fates_frozen.json.gz")
    hazards = load(folder / "daughter_competing_hazards_frozen.json.gz")
    if (
        bank["source_sha256"] != SOURCE_SHA
        or hazards["donor_sha256"] != PINS["daughter_fates_frozen.json.gz"]
    ):
        raise ValueError("Archived four-fate fits do not match the published donors")
    groups = source["groups"]
    # Common support includes all historical paired inputs. Preserve counts
    # from each successively narrower enrollment in the saved results.
    paired = {arm: eligible(group, True) for arm, group in groups.items()}
    calibration = {}
    for arm, rows in paired.items():
        calibration[arm] = {}
        for h in TRAIN_HOURS:
            take = [r for r in rows if r["hour"] == h]
            calibration[arm][h] = (min_forecasts(take, h, min_models)["min_history"], [r["y"] for r in take])
    arms = {}
    for arm, rows in paired.items():
        archived_donors = [r for name, cohort in bank["donors"].items() if name != arm for r in cohort]
        offsets = donor_offsets(select_donors(calibration, arm))
        donors = [
            r for other, group in paired.items() if other != arm for r in group if r["hour"] in TRAIN_HOURS
        ]
        decisions = []
        staged = []
        for h in TEST:
            take = [r for r in rows if r["hour"] == h]
            p = min_forecasts(take, h, min_models)
            for offset in (6, 12):
                p[f"min_history_origin_plus{offset}"] = min_forecasts(take, h, min_models, offset)[
                    "min_history"
                ]
            p["min_history_contiguous"] = min_forecasts(take, h, min_models, continuous=True)["min_history"]
            p["adjusted_history"] = expit(logit(p["min_history"]) + np.interp(h, TRAIN_HOURS, offsets))
            for label, model in (("earlier_Min", previous["min"]), ("other", previous["arms"][arm])):
                old = historical_probabilities(take, model)
                for mode, key in (("age", "age"), ("level", "current"), ("velocity", "history")):
                    p[label + "_" + key] = old[mode]
            for mode, key in (
                ("velocity", "other_DHB_neighbors"),
                ("paired_velocity", "other_paired_neighbors"),
            ):
                p[key] = neighbors(donors, take, mode, True)
            p.update(four_fates(take, archived_donors, hazards["fits"][arm]))
            decisions.extend(take)
            staged.append(p)
        predictions = {m: np.concatenate([piece[m] for piece in staged]) for m in staged[0]}
        summary = summarize(decisions, predictions)
        summary["offsets"] = dict(
            donors=list(select_donors(calibration, arm)), clocks=TRAIN_HOURS, offsets=offsets
        )
        summary["coverage"] = dict(
            raw_ids=source["source_ids"][arm],
            on_support=sum(r["hour"] in TEST for r in groups[arm]),
            both_DHB=sum(r["hour"] in TEST for r in eligible(groups[arm], False)),
            paired=len(decisions),
        )
        summary["windows"] = [
            dict(
                id=r["id"],
                hour=r["hour"],
                age=r["age"],
                segment=r["segment"],
                cdk2=r["cdk2"],
                prior_cdk2=r["prior_cdk2"],
                y=r["y"],
                resolved=r["resolved"],
                exact=r["exact"],
                predictions={m: float(v[i]) for m, v in predictions.items()},
            )
            for i, r in enumerate(decisions)
        ]
        arms[arm] = summary
    aggregate = {}
    for label, selected in (("interventions", ARMS[1:]), ("all_arms", ARMS)):
        aggregate[label] = {
            subset: {
                m: {
                    k: float(np.mean([arms[a][subset]["means"][m][k] for a in selected]))
                    for k in ("brier", "auc", "predicted")
                }
                for m in predictions
            }
            for subset in ("all", "resolved", "exact")
        }
    return dict(
        arms=arms,
        means=aggregate,
        original_sha256=SOURCE_SHA,
        input_sha256={**PINS, "prepared": digest(path)},
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("prepared", "results", "out"):
        cli.add_argument(field, type=Path)
    a = cli.parse_args()
    save(a.out, score(a.prepared, a.results))
