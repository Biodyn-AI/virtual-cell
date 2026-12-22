"""Check true time-prefix invariance and stronger matched clocks on the released held predictions."""

import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kinase_division import auc
from lineage_clock import MCF, RPE, children_of, features, label, load, observed_by, read_movie, save
from lineage_clock_h9 import cases, cycles
from lineage_clock_skin import histories, known_intervals, read_cells, relatives


def track_prefix_audit(folder):
    counts = {}
    with TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").exists() else None) as work:
        for movie in (*MCF, *RPE):
            source = folder / (movie + ".csv.gz")
            full = read_movie(source)
            cutoff = 72 if movie in MCF else 216
            until = Path(work) / (movie + ".csv.gz")
            with gzip.open(source, "rt") as src, gzip.open(until, "wt") as dest:
                read = csv.DictReader(src)
                write = csv.DictWriter(dest, fieldnames=read.fieldnames)
                write.writeheader()
                for row in read:
                    if int(row["frame_index"]) <= cutoff:
                        write.writerow(row)
            past = read_movie(until)
            all_rel = children_of(full)
            past_rel = children_of(past)
            n = nprev = historical = 0
            for name, original in full.items():
                x = features(original, cutoff)
                xp = features(past[name], cutoff) if name in past else None
                if x != xp:
                    raise ValueError(f"Future rows changed a predictor at {movie}/{name}")
                n += int(x is not None)
                if name in past and features(original, cutoff - 24) is not None:
                    if observed_by(name, cutoff - 24, full, all_rel) != observed_by(
                        name, cutoff - 24, past, past_rel
                    ):
                        raise ValueError("Future rows changed recent observed rate")
                    historical += int(
                        label(name, cutoff - 24, full, all_rel) != label(name, cutoff - 24, past, past_rel)
                    )
                    nprev += 1
            counts[movie] = {
                "cutoff_frame": cutoff,
                "eligible": n,
                "prior_interval_calls_checked": nprev,
                "original_rate_calls_affected": historical,
            }
    return counts


def skin_audit(folder):
    cells = read_cells(folder / "adult-s3.xlsx", True)
    links = relatives(cells)
    by_id = {c["id"]: c for c in cells}
    checks = 0
    # Select deterministic decision times spread over the entire original cohort.
    rr = histories(cells)
    for r in rr[:: max(1, len(rr) // 50)]:
        when = r["born"] + r["age"]
        past = [
            {**c, "end": c["end"] if c["end"] is not None and c["end"] <= when else None}
            for c in cells
            if c["born"] <= when
        ]
        new = relatives(past)
        cell = by_id[r["id"]]
        if known_intervals(cell, r["age"], links) != known_intervals(cell, r["age"], new):
            raise ValueError("Future events changed past family clock")
        checks += 1
    return checks


def extra_phase_baselines(folder, results):
    # Apply the previously used nearest/phase-age method to the H9 task as well.
    source = folder / "chao-fig1.xlsx"
    tr = cases(cycles(source, False))
    te = cases(cycles(source, True))
    preds = load(results / "lineage_clock_h9_frozen.json.gz")["rows"]
    if len(te) != len(preds):
        raise ValueError("Held decisions changed")
    pi = []
    er = []
    base = []
    cells = []
    for row, f in zip(te, preds):
        if (row["cell"], row["time"]) != (f["cell"], f["time"]):
            raise ValueError("ID mismatch")
        donors = [r for r in tr if r["stage"] == row["stage"]]
        distance = np.array([abs(r["stage_h"] - row["stage_h"]) for r in donors])
        nn = np.array([r["y"] for r in donors])[distance <= np.sort(distance)[min(29, len(distance) - 1)]]
        pi.append((nn.sum() + 0.5) / (len(nn) + 1))
        er.append(row["y"])
        base.append(f["predictions"]["km"])
        cells.append(row["cell"])
    pi, er, base = map(np.array, (pi, er, base))
    phase = np.array([r["predictions"]["phase_rate"] for r in preds])
    delta = np.column_stack([(p - er) ** 2 - (base - er) ** 2 for p in (pi, phase)])
    group = list({c: np.flatnonzero(np.array(cells) == c) for c in cells}.values())
    rng = np.random.default_rng(105)
    bs = [
        delta[np.concatenate([group[i] for i in rng.integers(len(group), size=len(group))])].mean(axis=0)
        for _ in range(1500)
    ]
    return {
        "nearest_stage": {"auc": auc(er, pi), "brier": float(np.mean((pi - er) ** 2))},
        "km_gain_over_nearest_ci95": np.quantile(bs, [0.025, 0.975], axis=0)[:, 0].tolist(),
        "km_gain_over_phase_only_ci95": np.quantile(bs, [0.025, 0.975], axis=0)[:, 1].tolist(),
    }


def changed_rates(results, assay):
    original = load(results / f"lineage_clock_{assay}_frozen.json.gz")
    online = load(results / f"lineage_clock_{assay}_online_frozen.json.gz")
    if original["models"] != online["models"]:
        raise ValueError("Donor parameters changed")
    count = 0
    for movie, rows in original["movies"].items():
        if len(rows) != len(online["movies"][movie]):
            raise ValueError("Decision count changed")
        for old, new in zip(rows, online["movies"][movie]):
            a = old["predictions"].pop("recent_rate")
            b = new["predictions"].pop("recent_rate")
            count += int(a != b)
            if old != new:
                raise ValueError("Rate repair changed another feature or prediction")
    return count


def contrast_intervals(folder, results, assay):
    source = folder / ("adult-s3.xlsx" if assay == "adult" else "roshan-s1.xlsx")
    cells = read_cells(
        source, assay == "adult", None if assay == "adult" else ((4, 6) if assay == "EGF0" else (6, 8))
    )
    ends = {c["id"]: c["end"] for c in cells}
    lock = load(results / f"lineage_clock_colony_{assay}_frozen.json.gz")
    groups = defaultdict(list)
    # Report direction and interval for specifically matched ablations; this is a retrospective audit.
    candidate, baseline = {
        "adult": ("colony", "local"),
        "EGF0": ("combined", "plain_blend"),
        "Y27632": ("local_family_colony", "local"),
    }[assay]
    for r in lock["rows"]:
        end = ends[r["id"]]
        if end is None:
            continue
        t = end - r["born"] - r["age"]
        y = int(t <= 6)
        a, b = (r["predictions"][m] for m in (candidate, baseline))
        groups[r["group"]].append([(b[0] - y) ** 2 - (a[0] - y) ** 2, abs(b[1] - t) - abs(a[1] - t)])
    blocks = list(map(np.array, groups.values()))
    rng = np.random.default_rng(333)
    bs = [
        np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]).mean(axis=0)
        for _ in range(2000)
    ]
    return {
        "candidate": candidate,
        "baseline": baseline,
        "brier_and_time_gain": np.concatenate(blocks).mean(axis=0).tolist(),
        "intervals_brier_time": np.quantile(bs, [0.025, 0.975], axis=0).T.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = {
        "track_prefix": track_prefix_audit(a.raw),
        "corrected_rates": {line: changed_rates(a.results, line) for line in ("MCF10A", "RPE1")},
        "skin_prefix_checks": skin_audit(a.raw),
        "h9_stronger_baseline": extra_phase_baselines(a.raw, a.results),
        "skin_individual_contrasts": {
            arm: contrast_intervals(a.raw, a.results, arm) for arm in ("adult", "EGF0", "Y27632")
        },
    }
    save(a.output, out)
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
