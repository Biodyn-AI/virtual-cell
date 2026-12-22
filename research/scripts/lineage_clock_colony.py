"""Evaluate local colony clocks and a family-aware donor prediction in keratinocyte cultures."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from lineage_clock_skin import AGES, bank, estimate, histories, read_cells, summarize, tuning


def past_indices(ends, durations, groups, row):
    observed = (ends <= row["born"] + row["age"]) & (durations > row["age"])
    return observed, observed & (groups == row["group"])


def mean_time(times, weights, age):
    order = np.argsort(times)
    t = times[order]
    w = weights[order]
    sum_w = w.sum()
    return np.array([w[t <= age + 6].sum() / sum_w, t[np.searchsorted(np.cumsum(w), sum_w / 2)] - age])


def prepare(folder, assay):
    if assay == "adult":
        return (read_cells(folder / "roshan-s1.xlsx", False), read_cells(folder / "adult-s3.xlsx", True))
    sheets = (4, 6) if assay == "EGF0" else (6, 8)
    return read_cells(folder / "adult-s3.xlsx", True), read_cells(folder / "roshan-s1.xlsx", False, sheets)


def freeze(folder, assay):
    donor, recipient = prepare(folder, assay)
    train = histories(donor)
    rows = histories(recipient)
    widths = tuning(train, donor)
    donors = bank(train, donor)
    reference = {c["id"]: c for c in recipient}
    for age in AGES:
        # Include no outcome until that outcome was observed by the decision time.
        known = [r for r in rows if r["age"] == age and reference[r["id"]]["end"] is not None]
        ends = np.array([reference[r["id"]]["end"] for r in known])
        times = ends - np.array([r["born"] for r in known])
        groups = np.array([r["group"] for r in known])
        relatives = {
            k: np.array([r[k] if r[k] is not None else np.nan for r in known]) for k in ("sister", "mother")
        }
        for r in (sample for sample in rows if sample["age"] == age):
            b = donors[age]
            donor_clock = np.array(estimate(r, b))
            family = np.array(estimate(r, b, widths["family"]))
            mother = np.array(estimate(r, b, widths["maternal"], False))
            past, same = past_indices(ends, times, groups, r)
            other = past & ~same
            local = mean_time(times[other], np.ones(other.sum()), age) if other.sum() >= 20 else donor_clock
            weights = np.ones(past.sum())
            for k in ("mother", "sister"):
                src = relatives[k][past]
                if r[k] is not None:
                    weights *= np.where(
                        np.isfinite(src),
                        0.02 + 0.98 * np.exp(-0.5 * ((src - r[k]) / widths["family"]) ** 2),
                        0.05,
                    )
                elif k == "sister":
                    weights *= np.where(np.isfinite(src), 0.1, 1.0)
            n = int(same.sum())
            colony = (n * mean_time(times[same], np.ones(n), age) + 20 * local) / (n + 20) if n else local
            w = weights.sum()
            family_colony = (
                (w * mean_time(times[past], weights, age) + 20 * colony) / (w + 20) if w else colony
            )
            forecasts = {
                "donor": donor_clock,
                "local": local,
                "colony": colony,
                "family": family,
                "maternal": mother,
                "plain_blend": (donor_clock + local) / 2,
                "family_local_mean": (family + local) / 2,
                "local_family_colony": family_colony,
                "combined": (family + family_colony) / 2,
            }
            for k, t in (
                ("24h_clock", 24),
                ("mother_clock", r["mother"]),
                ("sister_or_mother", r["sister"] if r["sister"] is not None else r["mother"]),
            ):
                forecasts[k] = donor_clock if t is None else np.array([float(t <= age + 6), max(0, t - age)])
            r["predictions"] = {k: v.tolist() for k, v in forecasts.items()}
    return {
        "assay": assay,
        "rows": rows,
        "widths": widths,
        "raw_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (folder / "adult-s3.xlsx", folder / "roshan-s1.xlsx")
        },
    }


def score(folder, fitted):
    for name, sha in fitted["raw_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError("Changed input")
    _, cells = prepare(folder, fitted["assay"])
    ends = {c["id"]: c["end"] for c in cells}
    rr = []
    for r in fitted["rows"]:
        end = ends[r["id"]]
        if end is None:
            continue
        delta = end - r["born"] - r["age"]
        if delta <= 0:
            raise ValueError("Not at risk")
        rr.append({**r, "outcome": int(delta <= 6), "remaining": delta})
    totals = summarize(rr)
    groups = defaultdict(list)
    for i, r in enumerate(rr):
        groups[r["group"]].append(i)
    # Bootstrap whole colonies, retaining repeated ages and all siblings together.
    idx = list(groups.values())
    rng = np.random.default_rng(124)
    cis = {}
    for metric in ("brier", "remaining_mae_h", "auc"):
        names = list(totals["scores"])
        best = (max if metric == "auc" else min)(
            (k for k in names if k != "combined"), key=lambda k: totals["scores"][k][metric]
        )
        yy = np.array([r["outcome"] for r in rr])
        t = np.array([r["remaining"] for r in rr])
        a, b = (np.array([r["predictions"][k] for r in rr]) for k in ("combined", best))
        delta = (
            (b[:, 0] - yy) ** 2 - (a[:, 0] - yy) ** 2
            if metric == "brier"
            else abs(b[:, 1] - t) - abs(a[:, 1] - t)
        )
        diffs = []
        for _ in range(1000):
            ix = np.concatenate([idx[i] for i in rng.integers(len(idx), size=len(idx))])
            if metric == "auc":
                if 0 < yy[ix].sum() < len(ix):
                    from kinase_division import auc

                    diffs.append(auc(yy[ix], a[ix, 0]) - auc(yy[ix], b[ix, 0]))
            else:
                diffs.append(float(delta[ix].mean()))
        cis[metric] = {"best_alternative": best, "gain_ci95": np.quantile(diffs, [0.025, 0.975]).tolist()}
    return {
        "all": totals,
        "by_age": {age: summarize([r for r in rr if r["age"] == age]) for age in AGES},
        "per_colony": {g: summarize([rr[i] for i in bins]) for g, bins in groups.items()},
        "paired_colony_bootstrap": cis,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--assay", choices=("adult", "EGF0", "Y27632"))
    p.add_argument("--frozen", type=Path)
    p.add_argument("--sha")
    a = p.parse_args()
    if a.mode == "freeze":
        if not a.assay:
            p.error("Choose an assay")
        out = freeze(a.folder, a.assay)
    else:
        if not a.frozen or hashlib.sha256(a.frozen.read_bytes()).hexdigest() != a.sha:
            p.error("Unexpected freeze")
        out = {"frozen_sha256": a.sha, **score(a.folder, load(a.frozen))}
    save(a.output, out)
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
