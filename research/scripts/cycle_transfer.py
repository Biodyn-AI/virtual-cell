"""Predict division in selected complete cycles using an external CDK2-onset clock."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from daughter_reporter_history import probabilities
from division_counts import ledger
from lineage_clock import load, save
from mammary_clock_external import FILES, read_source, sha, window
from phase_clock_transfer import chao_cycles, liu_cycles
from phase_exit_challenge_degron import original
from rb_inheritance_transfer import metrics

NEW_AGES = (7, 11, 15, 19, 23, 27)
OLD_AGES = (6, 12, 18, 24, 30)
AGES = tuple(sorted(NEW_AGES + OLD_AGES))
HORIZONS = (2, 4, 6, 8)
THRESHOLDS = (0.55, 0.7, 1.0)
PHASE_SOURCES = {
    "chao-fig1.xlsx": "d9dbacf954acd94593ad8a4fb4d5d00eba7634fab43d243f6a20c9e02b3f9081",
    "liu-fig3.mat": "4ef132c3a25cf25d1c119b2bba099279fa0f8275b76b9ac8d00d6714b515bd81",
}


def onset(signal, cadence, threshold):
    """Return (start, confirmation) of the first continuous 0.6-hour excursion."""
    run_start = None
    for frame in range(2 * cadence, len(signal)):
        if np.isfinite(signal[frame]) and signal[frame] >= threshold:
            if run_start is None:
                run_start = frame
            if frame - run_start >= int(np.ceil(0.6 * cadence)):
                return run_start / cadence, frame / cadence
        else:
            run_start = None
    return None


def elapsed_at(crossing, age):
    if crossing is None or crossing[1] > age:
        return None
    return age - crossing[0]


def describe(signal, cadence, ident, group, duration):
    observations = {}
    for age in AGES:
        if age >= duration:
            continue
        now = age * cadence
        level, _ = window(signal, now, frames_per_hour=cadence)
        prior, _ = window(signal, now - 3 * cadence, frames_per_hour=cadence)
        if level is not None and prior is not None:
            observations[str(age)] = [level, prior]
    return dict(
        id=ident,
        group=group,
        end=duration,
        observations=observations,
        crossings={str(t): onset(signal, cadence, t) for t in THRESHOLDS},
    )


def arora(raw, retinal, expected):
    cells = []
    seen = set()
    for group, base in FILES.items():
        name = base.replace("mcf10_", "rpehtert_") if retinal else base
        if sha(raw / name) != expected[name]:
            raise ValueError("Arora source identity differs")
        for signal, cell in read_source(raw / name, group, retinal):
            if cell["fingerprint"] in seen:
                continue
            seen.add(cell["fingerprint"])
            cells.append(describe(signal, 3 if retinal else 5, cell["id"], group, cell["end_hours"]))
    return cells


def min_completed(raw, expected):
    cells = []
    paths = sorted(raw.glob("cellinfo_*.mat"))
    if len(paths) != 8:
        raise ValueError("Eight Min fields required")
    for path in paths:
        if sha(path) != expected[path.name]:
            raise ValueError("Unexpected Min movie")
        tracks = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["cells"])["cells"]
        _, birth, _, division, _, _, _ = ledger(tracks)
        for i in np.flatnonzero((birth >= 0) & (division > birth)):
            source = tracks[i].raw[birth[i] : division[i]]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = source[:, 12] / source[:, 10]
            ratio[~np.isfinite(ratio) | (ratio <= 0)] = np.nan
            cells.append(describe(ratio, 5, f"{path.stem}/{i+1}", path.stem, (division[i] - birth[i]) / 5))
    return cells


def freeze(min_raw, phase, cornwell, results):
    for name, digest in PHASE_SOURCES.items():
        if sha(phase / name) != digest:
            raise ValueError("Unexpected phase-duration source")
    chao = chao_cycles(phase / "chao-fig1.xlsx")
    liu = next(matrix for name, _, matrix, _ in liu_cycles(phase / "liu-fig3.mat") if name == "RPE")
    workbook = original(cornwell)
    try:
        rows = workbook["ED Fig. 10e"]
        header = next(rows.iter_rows(min_row=6, max_row=6, min_col=3, max_col=4, values_only=True))
        if header != ("Time since CDK2 > 0.7 (hrs)", "Time to mitosis (hrs)"):
            raise ValueError("Cornwell phase clock changed")
        donors = [
            [float(a), float(d)]
            for a, d in rows.iter_rows(min_row=7, min_col=3, max_col=4, values_only=True)
            if isinstance(a, (float, int)) and isinstance(d, (float, int))
        ]
    finally:
        workbook.close()
    if len(donors) != 280 or np.min(donors) < 0:
        raise ValueError("Incomplete phase-specific reference")
    min_hash = load(results / "hms_growth_adaptive_input.json.gz")["sha256"]
    return dict(
        min_cells=min_completed(min_raw, min_hash),
        chao=chao.tolist(),
        liu=liu.tolist(),
        cornwell=donors,
        min_sha256={n: v for n, v in min_hash.items() if n.startswith("cellinfo_")},
        phase_sha256={
            **PHASE_SOURCES,
            "41586_2023_6274_MOESM23_ESM.xlsx": sha(cornwell / "41586_2023_6274_MOESM23_ESM.xlsx"),
        },
    )


def duration_risk(durations, age, horizon):
    times = np.asarray(durations, float)
    at_risk = times > age + 1.0e-8
    return float((0.5 + np.sum(at_risk & (times <= age + horizon + 1.0e-8))) / (1 + np.sum(at_risk)))


def phase_reference(donors, elapsed, horizon):
    distance = -0.5 * ((donors[:, 0] - elapsed) / 2) ** 2
    weights = np.exp(distance - distance.max())
    return float((0.5 + np.sum(weights * (donors[:, 1] <= horizon + 1.0e-8))) / (1 + sum(weights)))


def library(cells):
    by_age = {}
    for age in AGES:
        valid = [c for c in cells if str(age) in c["observations"]]
        end = np.array([c["end"] for c in valid])
        observed = np.array([c["observations"][str(age)] for c in valid]).reshape((-1, 2))
        unseen = {
            str(t): np.array([elapsed_at(c["crossings"][str(t)], age) is None for c in valid], bool)
            for t in THRESHOLDS
        }
        by_age[age] = dict(end=end, levels=observed, unseen=unseen)
    durations = {
        str(t): np.array(
            [c["end"] - c["crossings"][str(t)][0] for c in cells if c["crossings"][str(t)] is not None]
        )
        for t in THRESHOLDS
    }
    return dict(ages=by_age, phase=durations, ends=np.array([c["end"] for c in cells]))


def preonset_risk(lib, age, horizon, key):
    traces = lib["ages"][age]
    return duration_risk(traces["end"][traces["unseen"][key]], age, horizon)


def transfer_risk(lib, age, horizon, key, elapsed):
    if elapsed is None:
        return preonset_risk(lib, age, horizon, key)
    return duration_risk(lib["phase"][key], elapsed, horizon)


def nearest(lib, age, horizon, current):
    r = lib["ages"][age]
    previous = r["levels"]
    if not len(previous):
        return 0.5
    # Shared CDK2 level at an identical physical age is the strongest historical
    # completed-cycle comparator in RPE. Keep fixed 128-neighbor support.
    distance = abs(previous[:, 0] - current)
    ids = np.argsort(distance, kind="stable")[:128]
    return duration_risk(r["end"][ids], age, horizon)


def models_for_cell(age, horizon, level, elapsed, local, other, ref, retinal):
    key = str(0.7)
    d = {
        "Min_complete_age": duration_risk(ref["min"]["ends"], age, horizon),
        "Min_complete_neighbors": nearest(ref["min"], age, horizon, level),
        "opposite_Arora_age": duration_risk(other["ends"], age, horizon),
        "local_other_groups_age": duration_risk(local["ends"], age, horizon),
    }
    for name, stages in ref["rpe"].items():
        d[name + "_age"] = duration_risk(stages.sum(1), age, horizon)
    age_clock = np.mean([d["Chao_age"], d["Liu_age"]]) if retinal else d["Min_complete_age"]
    d["tissue_age"] = float(age_clock)
    for threshold in THRESHOLDS:
        name = str(threshold)
        delay = elapsed[name]
        if delay is None:
            phase = preonset_risk(ref["min"], age, horizon, name)
        else:
            phase = phase_reference(ref["cornwell"], delay, horizon)
        d["external_phase_" + name] = phase
    d["external_phase_age"] = 0.5 * (age_clock + d["external_phase_" + key])
    d["Min_complete_phase"] = transfer_risk(ref["min"], age, horizon, key, elapsed[key])
    d["opposite_Arora_phase"] = transfer_risk(other, age, horizon, key, elapsed[key])
    d["local_other_groups_phase"] = transfer_risk(local, age, horizon, key, elapsed[key])
    d["local_age_external_phase"] = 0.5 * (d["local_other_groups_age"] + d["external_phase_" + key])
    return d


def bootstrap(rows, pred, base):
    y = np.array([r["event"] for r in rows], bool)
    delta = (y - np.array([r["p"][base] for r in rows])) ** 2 - (
        y - np.array([r["p"][pred] for r in rows])
    ) ** 2
    rng = np.random.default_rng(28514656)
    summed = np.zeros(3000)
    n = np.zeros(3000)
    for group in sorted({r["group"] for r in rows}):
        ids = sorted({r["id"] for r in rows if r["group"] == group})
        selected = [[i for i, r in enumerate(rows) if r["id"] == ident] for ident in ids]
        samples = rng.integers(0, len(ids), size=(len(summed), len(ids)))
        summed += np.asarray([sum(delta[ix]) for ix in selected])[samples].sum(1)
        n += np.asarray([len(ix) for ix in selected])[samples].sum(1)
    return dict(gain=float(delta.mean()), interval=np.quantile(summed / n, [0.025, 0.975]).tolist())


def summarize(rows):
    y = np.array([r["event"] for r in rows], bool)
    return {k: metrics(y, np.array([r["p"][k] for r in rows])) for k in rows[0]["p"]}


def receiver(cells, opposite, ref, fitted, retinal):
    other = library(opposite)
    groups = {g: library([c for c in cells if c["group"] != g]) for g in FILES}
    cohorts = {}
    for grid, ages in (("new", NEW_AGES), ("previous", OLD_AGES)):
        cohorts[grid] = {}
        for horizon in HORIZONS:
            rows = []
            for c in cells:
                for age in ages:
                    if str(age) not in c["observations"]:
                        continue
                    level, prior = c["observations"][str(age)]
                    elapsed = {key: elapsed_at(value, age) for key, value in c["crossings"].items()}
                    p = models_for_cell(age, horizon, level, elapsed, groups[c["group"]], other, ref, retinal)
                    rows.append(
                        dict(
                            id=c["id"],
                            group=c["group"],
                            age=age,
                            level=level,
                            prior=prior,
                            elapsed=elapsed[str(0.7)],
                            event=bool(c["end"] <= age + horizon),
                            p=p,
                        )
                    )
            if horizon == 6:
                x = [
                    dict(age=r["age"], cdk2=r["level"], prior_cdk2=r["prior"], hour=0, active=False)
                    for r in rows
                ]
                for name, pred in probabilities(x, fitted).items():
                    for r, p in zip(rows, pred):
                        r["p"]["frozen_Min_" + name] = float(p)
            intervals = {}
            for baseline in [
                "Min_complete_neighbors",
                "tissue_age",
                "local_other_groups_age",
                "external_phase_0.7",
            ] + (["frozen_Min_velocity"] if horizon == 6 else []):
                intervals[baseline] = bootstrap(rows, "external_phase_age", baseline)
            subsets = {}
            for label, part in (
                ("onset", [r for r in rows if r["elapsed"] is not None]),
                ("no_onset", [r for r in rows if r["elapsed"] is None]),
            ):
                if part:
                    subsets[label] = dict(n=len(part), scores=summarize(part))
            cohorts[grid][str(horizon)] = dict(
                n=len(rows),
                cells=len({r["id"] for r in rows}),
                events=sum(r["event"] for r in rows),
                scores=summarize(rows),
                subsets=subsets,
                paired=intervals,
                rows=rows,
            )
    return cohorts


def score(frozen, raw, results):
    observed = {}
    for group, prefix in (("mammary", ""), ("retinal", "retinal_")):
        expected = load(results / ("mammary_clock_external_" + prefix + "observed.json.gz"))
        observed[group] = arora(raw, group == "retinal", expected["source_sha256"])
        if {c["id"] for c in observed[group]} != {c["id"] for c in expected["cells"]}:
            raise ValueError("Unmatched original identities")
    ref = dict(
        min=library(frozen["min_cells"]),
        rpe={k: np.array(frozen[src]) for k, src in (("Chao", "chao"), ("Liu", "liu"))},
        cornwell=np.array(frozen["cornwell"]),
    )
    h = load(results / "daughter_reporter_history_frozen.json.gz")["min"]
    scores = {
        name: receiver(
            cells, observed["mammary" if name == "retinal" else "retinal"], ref, h, name == "retinal"
        )
        for name, cells in observed.items()
    }
    clocks = {
        "Min": ref["min"]["phase"]["0.7"],
        **{k: a[:, 1:].sum(1) for k, a in ref["rpe"].items()},
        **{name: library(cells)["phase"]["0.7"] for name, cells in observed.items()},
    }
    reverse = {}
    for horizon in HORIZONS:
        rows = []
        for i, (elapsed, remaining) in enumerate(ref["cornwell"]):
            if remaining <= 0:
                continue
            pred = {k: duration_risk(durations, elapsed, horizon) for k, durations in clocks.items()}
            rows.append(
                dict(
                    id=str(i),
                    group="DMSO",
                    elapsed=float(elapsed),
                    event=bool(remaining <= horizon + 1.0e-8),
                    p=pred,
                )
            )
        reverse[str(horizon)] = dict(
            n=len(rows),
            events=sum(r["event"] for r in rows),
            scores=summarize(rows),
            rows=rows,
            paired={k: bootstrap(rows, "retinal", k) for k in ("Chao", "Liu", "Min", "mammary")},
        )
    return dict(
        Arora=scores,
        Cornwell=reverse,
        clock_support={k: {"cells": len(arr), "median": float(np.median(arr))} for k, arr in clocks.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for stage, names in (
        ("freeze", ("min_raw", "phase", "cornwell", "results", "out")),
        ("score", ("frozen", "arora", "results", "out")),
    ):
        cmd = sub.add_parser(stage)
        for key in names:
            cmd.add_argument(key, type=Path)
        if stage == "score":
            cmd.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if args.command == "freeze":
        value = freeze(args.min_raw, args.phase, args.cornwell, args.results)
    else:
        if sha(args.frozen) != args.sha256:
            cli.error("Unexpected frozen clock reference")
        value = score(load(args.frozen), args.arora, args.results)
        value["frozen_sha256"] = args.sha256
    save(args.out, value)
