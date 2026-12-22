"""Transfer a four-stage semi-Markov division clock between independently imaged human cells."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import gamma

from division_renewal import km_table
from kinase_division import auc
from lineage_clock import RPE, STAGES, apply, children_of, label, load, read_movie, save, windows
from lineage_clock_skin import workbook_rows

PHASES = (*STAGES, "M")
CHAO_FRAME_H = 1 / 6


def episodes(tracks):
    """Collect right-censored durations only when a phase entry was actually seen."""
    children = children_of(tracks)
    intervals = {phase: [] for phase in PHASES}
    for key, t in tracks.items():
        frames, phase = t["frame"], t["phase"]
        changes = np.flatnonzero((phase[1:] != phase[:-1]) | (np.diff(frames) != 1)) + 1
        for start, stop in zip(np.r_[0, changes], np.r_[changes, len(frames)]):
            name = phase[start]
            if name not in PHASES or (start == 0 and (key == t["parent"] or name != "G1")):
                continue
            if start and (
                frames[start] != frames[start - 1] + 1 or phase[start - 1] != PHASES[PHASES.index(name) - 1]
            ):
                continue
            length = int(frames[stop - 1] - frames[start])
            observed = False
            if stop < len(frames) and frames[stop] == frames[stop - 1] + 1:
                observed = name != "M" and phase[stop] == PHASES[PHASES.index(name) + 1]
                if observed:
                    length += 1
            elif name == "M" and stop == len(frames):
                births = [tracks[k]["frame"][0] for k in children.get(key, [])]
                if (
                    len(births) == 2
                    and min(births) >= frames[stop - 1]
                    and max(births) <= frames[stop - 1] + 2
                ):
                    observed = True
                    length = int(max(births) - frames[start])
            if length > 0:
                intervals[name].append((length, bool(observed)))
    return intervals


def fit_laws(intervals):
    laws = {k: {} for k in ("gamma", "exponential", "km")}
    for name, obs in intervals.items():
        t = np.array([r[0] for r in obs])
        event = np.array([r[1] for r in obs], dtype=bool)
        if not event.any():
            raise ValueError("No observed exit in " + name)
        exp_scale = float(t.sum() / event.sum())

        def nll(theta):
            shape, scale = np.exp(theta)
            return -np.sum(gamma.logpdf(t[event], shape, scale=scale)) - np.sum(
                gamma.logsf(t[~event], shape, scale=scale)
            )

        fitted = minimize(
            nll, [0, np.log(exp_scale)], method="Nelder-Mead", bounds=np.log([[0.3, 40], [0.1, 3000]])
        )
        if not fitted.success:
            raise ValueError(fitted.message)
        shape, scale = np.exp(fitted.x)
        laws["gamma"][name] = {"kind": "gamma", "shape": shape, "scale": scale}
        laws["exponential"][name] = {"kind": "gamma", "shape": 1.0, "scale": exp_scale}
        km = km_table(t, event)
        laws["km"][name] = {"kind": "km", "time": km["times"], "survival": km["survival"]}
    return laws


def probability(phase, age_frames, laws, horizon=24):
    dist = np.r_[1.0, np.zeros(horizon)]
    for name in PHASES[PHASES.index(phase) :]:
        age = age_frames if name == phase else 0
        times = np.arange(horizon + 1) + age
        law = laws[name]
        if law["kind"] == "gamma":
            log_survival = gamma.logsf(times, law["shape"], scale=law["scale"])
            survival = np.exp(log_survival - log_survival[0])
        else:
            survival = np.r_[1.0, law["survival"]][np.searchsorted(law["time"], times, side="right")]
            if survival[0] <= 0:
                return 0.0
            survival = survival / survival[0]
        dist = np.convolve(dist, np.r_[0.0, -np.diff(survival)])[: horizon + 1]
    return float(np.clip(dist.sum(), 0, 1))


def freeze(folder, weights):
    all_intervals = defaultdict(list)
    donor = []
    for movie in RPE:
        tt = read_movie(folder / (movie + ".csv.gz"))
        children = children_of(tt)
        for k, v in episodes(tt).items():
            all_intervals[k].extend(v)
        for r in windows(tt, max(t["frame"][-1] for t in tt.values())):
            y = label(r["id"], r["frame"], tt, children)
            if y is not None:
                donor.append([r["stage"], r["stage_h"], r["observed_h"], r["known_birth"], y])
    laws = fit_laws(all_intervals)
    return {
        "laws": laws,
        "intervals_frames": all_intervals,
        "donor_landmarks": donor,
        "previous_fit": weights["models"],
        "input_sha256": weights["input_sha256"],
    }


def target_rows(path):
    for name, table in workbook_rows(path, 2):
        for j, row in enumerate(table):
            raw = [row.get(n) for n in (4, 5, 6, 7, 8)]
            if not all(isinstance(v, float) for v in raw) or min(np.diff(raw)) <= 0:
                continue
            raw = np.array(raw)
            g1 = row.get(10)
            if not isinstance(g1, float):
                continue
            # Complete source trajectories use ten-minute frames; the duration
            # column cross-checks the units without setting any receiving clock.
            if abs((raw[1] - raw[0]) * CHAO_FRAME_H - g1) > 0.18:
                continue
            hours = (raw - raw[0]) * CHAO_FRAME_H
            for t in np.arange(2.0, hours[3], 2.0):
                stage = int(np.searchsorted(hours[1:4], t, side="right"))
                yield {
                    "cell": name + "/" + str(j + 1),
                    "line": name,
                    "time": t,
                    "phase": STAGES[stage],
                    "elapsed": t - hours[stage],
                    "future": float(hours[-1] - t),
                }


def predict(r, frozen, cache):
    stage = r["phase"]
    time = r["time"]
    age = r["elapsed"]
    old = frozen["previous_fit"]
    donors = frozen["donor_landmarks"]
    sample = np.array([[a[1], a[4]] for a in donors if a[0] == stage])
    row = {"stage": stage, "stage_h": age, "entry_seen": True, "known_birth": True, "observed_h": time}
    predictions = {k: float(apply([row], "stage_clock", old["stage_clock"])[0]) for k in ["logistic"]}
    predictions["bounded_logistic"] = float(
        apply(
            [{**row, "stage_h": float(np.clip(age, min(sample[:, 0]), max(sample[:, 0])))}],
            "stage_clock",
            old["stage_clock"],
        )[0]
    )
    predictions["phase"] = old["phase_rate"][stage]
    predictions["constant"] = old["prevalence"]
    # Local averaging uses the nearest 30 donor decisions. Include all ties at
    # the boundary so donor file ordering cannot alter the prediction.
    distance = abs(sample[:, 0] - age)
    keep = distance <= np.sort(distance)[min(29, len(distance) - 1)]
    predictions["phase_nearest"] = (sample[keep, 1].sum() + 0.5) / (keep.sum() + 1)
    birth = np.array([[a[2], a[4]] for a in donors if a[3]])
    distance = abs(birth[:, 0] - time)
    keep = distance <= np.sort(distance)[min(29, len(distance) - 1)]
    predictions["age_nearest"] = (birth[keep, 1].sum() + 0.5) / (keep.sum() + 1)
    ix = (stage, int(round(12 * age)))
    if ix not in cache:
        cache[ix] = {k: probability(*ix, v) for k, v in frozen["laws"].items()}
    return {**predictions, **cache[ix]}


def receiving(path, frozen):
    rows = []
    cache = {}
    for item in target_rows(path):
        x = {k: v for k, v in item.items() if k != "future"}
        x["predictions"] = predict(x, frozen, cache)
        rows.append(x)
    return {"rows": rows, "recipient_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def summary(rows):
    if not rows:
        return None
    y = np.array([r["y"] for r in rows])
    cells = np.array([r["cell"] for r in rows])
    group, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    return {
        "decisions": len(rows),
        "events": int(y.sum()),
        "cells": len(group),
        "scores": {
            k: {
                "brier": float(np.mean((p - y) ** 2)),
                "cell_weighted_brier": float(np.average((p - y) ** 2, weights=1 / counts[inverse])),
                "auc": auc(y, p) if 0 < sum(y) < len(y) else None,
            }
            for k in rows[0]["predictions"]
            for p in [np.array([r["predictions"][k] for r in rows])]
        },
    }


def score(path, forecast):
    if hashlib.sha256(path.read_bytes()).hexdigest() != forecast["recipient_sha256"]:
        raise ValueError("Recipient changed")
    ground = {(r["cell"], r["time"]): int(r["future"] <= 2 + 1.0e-8) for r in target_rows(path)}
    if len(ground) != len(forecast["rows"]):
        raise ValueError("Different at-risk observations")
    rr = [{**r, "y": ground[r["cell"], r["time"]]} for r in forecast["rows"]]
    report = {}
    for line in ("RPE", "U2OS"):
        rows = [r for r in rr if r["line"] == line]
        totals = summary(rows)
        if not totals:
            raise ValueError("No interpretable complete cycles for " + line)
        groups = defaultdict(list)
        for r in rows:
            groups[r["cell"]].append(r)
        families = list(groups.values())
        rng = np.random.default_rng(19)
        competitor = min(
            (k for k in totals["scores"] if k != "gamma"), key=lambda k: totals["scores"][k]["brier"]
        )
        diffs = []
        for _ in range(1500):
            one = [r for i in rng.integers(len(families), size=len(families)) for r in families[i]]
            diffs.append(
                np.mean(
                    [
                        (r["predictions"][competitor] - r["y"]) ** 2
                        - (r["predictions"]["gamma"] - r["y"]) ** 2
                        for r in one
                    ]
                )
            )
        report[line] = {
            "all": totals,
            "by_stage": {s: summary([r for r in rows if r["phase"] == s]) for s in STAGES},
            "best_alternative": competitor,
            "gamma_brier_gain_ci95": np.quantile(diffs, [0.025, 0.975]).tolist(),
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "predict", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sha", required=True)
    a = p.parse_args()
    if hashlib.sha256(a.input.read_bytes()).hexdigest() != a.sha:
        p.error("Unexpected input digest")
    lock = load(a.input)
    source = a.folder / "chao-fig1.xlsx"
    if a.mode == "train":
        out = freeze(a.folder, lock)
    else:
        out = receiving(source, lock) if a.mode == "predict" else score(source, lock)
    save(a.output, {"upstream_sha256": a.sha, **out})
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
