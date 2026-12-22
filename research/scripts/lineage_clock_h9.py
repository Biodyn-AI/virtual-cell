"""Calibrate measured cell-cycle stage durations on complete donor-cell trajectories."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from lineage_clock import STAGES, apply, fit, load, save
from lineage_clock_phase import CHAO_FRAME_H, PHASES, fit_laws, probability, summary
from lineage_clock_skin import workbook_rows


def cycles(path, receiving):
    collected = []
    for name, table in workbook_rows(path, 3 if receiving else 2):
        if (name == "H9") != receiving:
            continue
        for j, row in enumerate(table):
            raw = [row.get(n) for n in (4, 5, 6, 7, 8)]
            if receiving and row.get(9) is not None:
                continue
            if (
                not all(isinstance(v, float) for v in raw)
                or min(np.diff(raw)) <= 0
                or not isinstance(row.get(10), float)
            ):
                continue
            raw = np.array(raw)
            g1 = row[10]
            if abs((raw[1] - raw[0]) * CHAO_FRAME_H - g1) > 0.18:
                continue
            collected.append(
                {"cell": f"{name}/{j+1}", "line": name, "durations": (np.diff(raw) * CHAO_FRAME_H).tolist()}
            )
    return collected


def cases(cycles):
    rows = []
    for cell in cycles:
        x = np.r_[0.0, np.cumsum(cell["durations"])]
        for t in np.arange(2.0, x[3] - 1.0e-8, 2.0):
            i = np.searchsorted(x[1:4], t + 1.0e-8, side="right")
            rows.append(
                {
                    "cell": cell["cell"],
                    "line": cell["line"],
                    "time": t,
                    "observed_h": t,
                    "known_birth": True,
                    "stage": PHASES[i],
                    "stage_h": max(0.0, t - x[i]),
                    "entry_seen": True,
                    "y": int(x[-1] - t <= 2 + 1.0e-8),
                }
            )
    return rows


def direct(durations, stage, elapsed, horizon):
    i = PHASES.index(stage)
    still = durations[:, i] > elapsed + 1.0e-8
    # Beyond every completed donor stay, repeat the longest observed stay
    # while retaining that donor's remaining later-phase durations.
    if not still.any():
        still = durations[:, i] >= max(durations[:, i]) - 1.0e-8
        elapsed = float(max(durations[:, i]))
    remaining = durations[still, i:].sum(axis=1) - elapsed
    return float(np.mean(remaining <= horizon + 1.0e-8))


def freeze(path, external):
    cc = cycles(path, False)
    matrix = np.array([c["durations"] for c in cc])
    rr = cases(cc)
    laws = fit_laws({s: [(int(round(12 * v)), True) for v in matrix[:, i]] for i, s in enumerate(PHASES)})
    # Choose slope regularization by holding out each donor cell type in turn.
    errors = {}
    for penalty in (1.0, 10.0, 100.0):
        costs = []
        for line in ("RPE", "U2OS"):
            tr = [r for r in rr if r["line"] != line]
            held = [r for r in rr if r["line"] == line]
            p = apply(held, "stage_clock", fit(tr, "stage_clock", penalty))
            costs.append(np.mean((p - np.array([r["y"] for r in held])) ** 2))
        errors[penalty] = np.mean(costs)
    return {
        "laws": laws,
        "external_gamma": external["laws"]["gamma"],
        "donor_cycles": cc,
        "logistic": fit(rr, "stage_clock", min(errors, key=errors.get)),
        "phase_rate": {p: float(np.mean([r["y"] for r in rr if r["stage"] == p])) for p in STAGES},
        "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def predict(path, frozen):
    records = cases(cycles(path, True))
    donors = np.array([c["durations"] for c in frozen["donor_cycles"]])
    cycle = donors.sum(axis=1)
    cache = {}
    for r in records:
        del r["y"]
        s = r["stage"]
        age = r["stage_h"]
        ix = (s, int(round(age * 12)))
        if ix not in cache:
            cache[ix] = {k: probability(*ix, v) for k, v in frozen["laws"].items()}
            cache[ix]["original_external_gamma"] = probability(*ix, frozen["external_gamma"])
            cache[ix]["direct_donor"] = direct(donors, s, age, 2.0)
        alive = cycle > r["time"]
        r["predictions"] = {
            **cache[ix],
            "phase_rate": frozen["phase_rate"][s],
            "age_only": float(np.mean(cycle[alive] <= r["time"] + 2)) if alive.any() else 1.0,
            "logistic": float(apply([r], "stage_clock", frozen["logistic"])[0]),
        }
    return {"rows": records, "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def score(path, frozen):
    ground = {(r["cell"], r["time"]): r["y"] for r in cases(cycles(path, True))}
    rr = [{**r, "y": ground[r["cell"], r["time"]]} for r in frozen["rows"]]
    totals = summary(rr)
    best = min((k for k in totals["scores"] if k != "gamma"), key=lambda k: totals["scores"][k]["brier"])
    cells = defaultdict(list)
    for r in rr:
        cells[r["cell"]].append(
            (r["predictions"][best] - r["y"]) ** 2 - (r["predictions"]["gamma"] - r["y"]) ** 2
        )
    groups = list(cells.values())
    rng = np.random.default_rng(891)
    draws = [
        np.mean([v for i in rng.integers(len(groups), size=len(groups)) for v in groups[i]])
        for q in range(1500)
    ]
    return {
        "all": totals,
        "best_comparator": best,
        "gamma_brier_gain_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "by_stage": {s: summary([r for r in rr if r["stage"] == s]) for s in STAGES},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "predict", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sha", required=True)
    a = p.parse_args()
    if hashlib.sha256(a.input.read_bytes()).hexdigest() != a.sha:
        p.error("Unexpected input")
    source = a.folder / "chao-fig1.xlsx"
    upstream = load(a.input)
    if a.mode != "train" and hashlib.sha256(source.read_bytes()).hexdigest() != upstream["raw_sha256"]:
        p.error("Changed workbook")
    out = {"train": freeze, "predict": predict, "score": score}[a.mode](source, upstream)
    save(a.output, {"upstream_sha256": a.sha, **out})
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
