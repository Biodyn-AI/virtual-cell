"""Forecast a mitosis in two hours from the observed interphase stage and tracked history."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from division_renewal import event_probability
from kinase_division import auc

RPE = ("copy_of_1_xy01_5min", "copy_of_1_xy19_5min", "src06_5min")
MCF = ("MCF10A_copy02_5min", "MCF10A_copy11_5min")
STAGES = ("G1", "S", "G2")


def save(path, content):
    path.write_bytes(gzip.compress(json.dumps(content, sort_keys=True, allow_nan=False).encode(), mtime=0))


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def read_movie(path):
    tracks = {}
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            name = row["cell_id"]
            t = tracks.setdefault(
                name,
                {
                    "id": name,
                    "family": row["track_id"],
                    "parent": row["parent_id"],
                    "frame": [],
                    "phase": [],
                    "area": [],
                },
            )
            if (row["parent_id"], row["track_id"]) != (t["parent"], t["family"]):
                # A handful of exported rows reuse the same cell ID in a different
                # tree. Keep the first observed identity and omit conflicting rows
                # as they arrive; earlier predictions remain available.
                continue
            xy = [
                np.fromstring(row[k].strip("[]"), sep=",") for k in ("mask_of_x_points", "mask_of_y_points")
            ]
            x, y = xy
            area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
            t["frame"].append(int(row["frame_index"]))
            t["phase"].append(row["phase"])
            t["area"].append(area)
    for t in tracks.values():
        order = np.argsort(t["frame"])
        for k in ("frame", "phase", "area"):
            t[k] = np.asarray(t[k])[order]
        frames, first, counts = np.unique(t["frame"], return_index=True, return_counts=True)
        if len(first) != len(t["frame"]):
            # Multiple segmentations at one time leave that frame ambiguous.
            # A duplicate at a later time must not disqualify an earlier forecast.
            phases = [str(t["phase"][i]) if n == 1 else "ambiguous" for i, n in zip(first, counts)]
            areas = [np.median(t["area"][i : i + n]) for i, n in zip(first, counts)]
            t.update(frame=frames, phase=np.array(phases), area=np.array(areas))
    return tracks


def features(t, frame):
    frames = t["frame"]
    i = np.searchsorted(frames, frame)
    if i == len(frames) or frames[i] != frame or t["phase"][i] not in STAGES:
        return None
    phase = t["phase"][: i + 1]
    changes = np.flatnonzero((phase[:-1] != phase[1:]) | (np.diff(frames[: i + 1]) != 1))
    j = int(changes[-1] + 1) if len(changes) else 0
    areas = t["area"][: i + 1]
    if min(areas) <= 0:
        return None
    k = np.searchsorted(frames[: i + 1], frame - 12)
    return {
        "stage": str(phase[-1]),
        "stage_h": float((frame - frames[j]) / 12),
        "entry_seen": bool(j and frames[j] == frames[j - 1] + 1),
        "known_birth": t["id"] != t["parent"],
        "observed_h": float((frame - frames[0]) / 12),
        "area_change": float(np.log(areas[-1] / areas[k])),
        "area_relative": float(np.log(areas[-1] / np.median(areas))),
    }


def label(name, frame, tracks, children):
    end = frame + 24
    offspring = [int(tracks[n]["frame"][0]) for n in children.get(name, [])]
    if len(offspring) == 2 and max(offspring) - min(offspring) <= 1 and frame < max(offspring) <= end:
        return 1
    return 0 if tracks[name]["frame"][-1] >= end else None


def observed_by(name, frame, tracks, children):
    """A past interval is a usable rate observation only if ascertainable at its end."""
    end = frame + 24
    births = [int(tracks[child]["frame"][0]) for child in children.get(name, [])]
    seen = [birth for birth in births if birth <= end]
    if len(seen) == 2 and max(seen) - min(seen) <= 1 and frame < max(seen):
        return 1
    frames = tracks[name]["frame"]
    i = np.searchsorted(frames, end)
    return 0 if i < len(frames) and frames[i] == end else None


def windows(tracks, horizon_end):
    rows = []
    for frame in range(24, horizon_end - 23, 24):
        for name, t in tracks.items():
            x = features(t, frame)
            if x is not None:
                rows.append({"id": name, "family": t["family"], "frame": frame, **x})
    return rows


def children_of(tracks):
    groups = defaultdict(list)
    for name, t in tracks.items():
        if t["parent"] != name:
            groups[t["parent"]].append(name)
    return groups


def inputs(rows, kind):
    out = []
    for r in rows:
        age = [np.log1p(r["observed_h"]), r["known_birth"]]
        stage = np.array([r["stage"] == s for s in STAGES], dtype=float)
        clock = [*stage, *(stage * np.log1p(r["stage_h"])), *(stage * r["entry_seen"])]
        if kind == "age":
            out.append(age)
        elif kind == "stage_clock":
            out.append(clock)
        else:
            out.append([*clock, *age, r["area_change"], r["area_relative"]])
    return np.array(out)


def fit(rows, kind, penalty):
    x = inputs(rows, kind)
    mean, sd = x.mean(axis=0), np.maximum(x.std(axis=0), 0.1)
    z = np.column_stack([np.ones(len(x)), (x - mean) / sd])
    y = np.array([r["y"] for r in rows])

    def loss(b):
        v = z @ b
        return (
            np.sum(np.logaddexp(0, v) - y * v) + 0.5 * penalty * (b[1:] @ b[1:]),
            z.T @ (expit(v) - y) + np.r_[0, penalty * b[1:]],
        )

    opt = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise ValueError(opt.message)
    return {"mean": mean.tolist(), "sd": sd.tolist(), "coef": opt.x.tolist(), "penalty": penalty}


def apply(rows, kind, fitted):
    b = np.array(fitted["coef"])
    return expit(b[0] + ((inputs(rows, kind) - fitted["mean"]) / fitted["sd"]) @ b[1:])


def training(folder, donors):
    groups = {}
    for movie in donors:
        tracks = read_movie(folder / (movie + ".csv.gz"))
        children = children_of(tracks)
        rows = windows(tracks, max(t["frame"][-1] for t in tracks.values()))
        for r in rows:
            r["y"] = label(r["id"], r["frame"], tracks, children)
        groups[movie] = [r for r in rows if r["y"] is not None]
    allrows = sum(groups.values(), [])
    fitted = {"prevalence": float(np.mean([r["y"] for r in allrows])), "phase_rate": {}}
    for phase in STAGES:
        yy = [r["y"] for r in allrows if r["stage"] == phase]
        fitted["phase_rate"][phase] = (sum(yy) + 0.5) / (len(yy) + 1)
    for kind in ("age", "stage_clock", "augmented"):
        costs = {}
        for penalty in (1.0, 10.0, 100.0):
            errors = []
            for key, held in groups.items():
                train = [r for m, rows in groups.items() if m != key for r in rows]
                y = np.array([r["y"] for r in held])
                errors.append(np.mean((apply(held, kind, fit(train, kind, penalty)) - y) ** 2))
            costs[penalty] = np.mean(errors)
        fitted[kind] = fit(allrows, kind, min(costs, key=costs.get))
    return fitted


def freeze(folder, donors, recipients, prior, historical_recent=False):
    fitted = training(folder, donors)
    past_interval = label if historical_recent else observed_by
    movies = {}
    for film in recipients:
        tracks = read_movie(folder / (film + ".csv.gz"))
        children = children_of(tracks)
        rows = windows(tracks, max(t["frame"][-1] for t in tracks.values()))
        preds = {k: apply(rows, k, fitted[k]) for k in ("age", "stage_clock", "augmented")}
        preds["prior_MCF10A"] = event_probability([r["observed_h"] for r in rows], 2, prior)
        history = {}
        for i, r in enumerate(rows):
            frame = r["frame"]
            if frame not in history:
                # Reappearance after this frame cannot resolve a current track gap.
                prev = [
                    past_interval(s["id"], frame - 24, tracks, children)
                    for s in rows
                    if s["frame"] == frame - 24
                ]
                yy = [v for v in prev if v is not None]
                history[frame] = (sum(yy) + 0.5) / (len(yy) + 1) if yy else fitted["prevalence"]
            r["predictions"] = {
                **{k: float(v[i]) for k, v in preds.items()},
                "constant": fitted["prevalence"],
                "recent_rate": history[frame],
                "phase": fitted["phase_rate"][r["stage"]],
            }
        movies[film] = rows
    return {
        "models": fitted,
        "donors": donors,
        "movies": movies,
        "input_sha256": {
            m: hashlib.sha256((folder / (m + ".csv.gz")).read_bytes()).hexdigest()
            for m in (*donors, *recipients)
        },
    }


def summarize(rows):
    y = np.array([r["y"] for r in rows])
    return {
        "count": len(rows),
        "divisions": int(y.sum()),
        "unique_cells": len(set(r["movie"] + "/" + r["id"] for r in rows)),
        "scores": {
            k: {
                "auc": auc(y, [r["predictions"][k] for r in rows]) if 0 < sum(y) < len(y) else None,
                "brier": float(np.mean((y - [r["predictions"][k] for r in rows]) ** 2)),
            }
            for k in rows[0]["predictions"]
        },
    }


def score(folder, frozen):
    rows, summaries = [], {}
    for m, rr in frozen["movies"].items():
        file = folder / (m + ".csv.gz")
        if hashlib.sha256(file.read_bytes()).hexdigest() != frozen["input_sha256"][m]:
            raise ValueError("Changed source trajectories")
        tracks = read_movie(file)
        children = children_of(tracks)
        complete = []
        for r in rr:
            fate = label(r["id"], r["frame"], tracks, children)
            if fate is not None:
                complete.append({**r, "movie": m, "y": fate})
        summaries[m] = {**summarize(complete), "censored": len(rr) - len(complete)}
        rows.extend(complete)
    pooled = summarize(rows)
    families = defaultdict(list)
    for r in rows:
        families[(r["movie"], r["family"])].append(r)
    groups = list(families.values())
    rng = np.random.default_rng(103)
    intervals = {}
    all_scores = pooled["scores"]
    for metric in ("brier", "auc"):
        baseline = (min if metric == "brier" else max)(
            (k for k in all_scores if k != "augmented"), key=lambda k: all_scores[k][metric]
        )
        diffs = []
        for _ in range(1000):
            sample = [r for i in rng.integers(len(groups), size=len(groups)) for r in groups[i]]
            y = np.array([r["y"] for r in sample])
            if not 0 < sum(y) < len(y):
                continue
            a, b = (np.array([r["predictions"][k] for r in sample]) for k in ("augmented", baseline))
            diffs.append(
                float(np.mean((y - b) ** 2 - (y - a) ** 2)) if metric == "brier" else auc(y, a) - auc(y, b)
            )
        intervals[metric] = {"comparator": baseline, "gain_ci95": np.quantile(diffs, [0.025, 0.975]).tolist()}
    return {
        "pooled": pooled,
        "movies": summaries,
        "paired_family_bootstrap": intervals,
        "known_birth": (
            summarize([r for r in rows if r["known_birth"]]) if any(r["known_birth"] for r in rows) else None
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--receiving", choices=("MCF10A", "RPE1"))
    p.add_argument("--prior", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--sha")
    p.add_argument("--historical-recent", action="store_true", help="Reproduce the original rate comparator.")
    a = p.parse_args()
    if a.mode == "freeze":
        if not (a.receiving and a.prior):
            p.error("Specify receiving line and prior")
        donor, recipient = (RPE, MCF) if a.receiving == "MCF10A" else (MCF, RPE)
        v = freeze(a.folder, donor, recipient, load(a.prior)["renewal"], a.historical_recent)
    else:
        if not a.frozen or hashlib.sha256(a.frozen.read_bytes()).hexdigest() != a.sha:
            p.error("Frozen prediction identity differs")
        v = {"frozen_sha256": a.sha, **score(a.folder, load(a.frozen))}
    save(a.output, v)
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
