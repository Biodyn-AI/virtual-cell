"""Score matched early-only mass forecasts and reselect all rivals per exact date resample."""

import argparse
import json
from itertools import combinations
from math import comb, factorial
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_source import digest
from repeat_morphology_mass_gate import validate
from repeat_morphology_mass_models import balanced


def multinomial_counts(n):
    cells = []
    for bars in combinations(range(2 * n - 1), n - 1):
        edges = (-1, *bars, 2 * n - 1)
        cells.append([edges[i + 1] - edges[i] - 1 for i in range(n)])
    counts = np.asarray(cells)
    facts = np.asarray([factorial(k) for k in range(n + 1)], dtype=float)
    prob = factorial(n) / np.prod(facts[counts], axis=1) / n**n
    return counts, prob


def quantile(values, weights, q):
    order = np.argsort(values, kind="stable")
    return float(
        values[order[np.searchsorted(np.cumsum(weights[order]), q * weights.sum())]]
    )


def paired_gain(date_errors, candidate, names, family=32):
    n = len(date_errors)
    mask = np.arange(len(names)) != candidate
    score = date_errors.mean(0)
    rivals = np.flatnonzero(mask)
    best = int(rivals[np.argmin(score[mask])])
    counts, p = multinomial_counts(n)
    boot = counts @ date_errors / n
    delta = np.min(boot[:, mask], axis=1) - boot[:, candidate]
    diff = date_errors[:, best] - date_errors[:, candidate]
    wins = int((diff > 0).sum())
    nontie = int((diff != 0).sum())
    sign = sum(comb(nontie, k) for k in range(wins, nontie + 1)) / 2**nontie
    leave = []
    if n > 1:
        for i in range(n):
            held = np.delete(date_errors, i, axis=0).mean(0)
            leave.append(float(held[mask].min() - held[candidate]))
    return {
        "nominee": names[candidate],
        "score": float(score[candidate]),
        "best_rival": names[best],
        "rival_score": float(score[best]),
        "gain": float(score[best] - score[candidate]),
        "rank": 1 + int((score < score[candidate] - 1e-12).sum()),
        "field_size": len(names),
        "two_sided_95": [quantile(delta, p, 0.025), quantile(delta, p, 0.975)],
        "adjusted_one_sided_lower": quantile(delta, p, 0.05 / (family * (family + 1))),
        "date_count": n,
        "date_wins_against_point_best": wins,
        "nontied_dates": nontie,
        "descriptive_exact_sign_p_against_point_best": sign,
        "leave_date_out_gain": leave,
        "number_of_distinct_bootstrap_weight_vectors": len(counts),
    }


def tables(frame, err):
    by = frame.groupby("date", sort=True).indices
    dates = sorted(by)
    return dates, np.array(
        [
            np.average(err[index], axis=0, weights=balanced(frame.iloc[index]))
            for index in (by[d] for d in dates)
        ]
    )


def score(root, source, authorized, extension=None, extension_sha=None):
    seal = validate(
        root / "f32_joint_numeric_seal.json",
        source / "registry.json",
        source / "issued.csv",
        authorized,
    )
    receipt = json.loads((source / "held_receipt.json").read_text())
    if receipt["outcomes_sha256"] != digest(source / "held_outcomes.csv"):
        raise ValueError("Unsigned held measurements")
    physical = pd.read_csv(source / "issued.csv", float_precision="round_trip")
    frame = physical[physical.role == "test"].merge(
        pd.read_csv(source / "held_outcomes.csv", float_precision="round_trip"),
        on="track_id",
        validate="1:1",
    )
    with np.load(root / seal["forecast"]) as bank:
        if bank["ids"].tolist() != frame.track_id.tolist():
            raise ValueError("Target cells lost, reordered or substituted")
        names = bank["names"].tolist()
        values = bank["values"]
        pg = bank["mass8"]
    family = 32
    nominee = seal["nominee"]
    if extension is not None:
        from repeat_morphology_mass_extension import verify

        receipt35 = verify(
            extension / "f35_joint_numeric_seal.json",
            root / "f32_joint_numeric_seal.json",
            source / "issued.csv",
            extension_sha,
        )
        with np.load(extension / "additional.npz") as bank:
            if bank["ids"].tolist() != frame.track_id.tolist():
                raise ValueError(
                    "Secondary forecast contains a different physical track"
                )
            more = bank["values"]
            values = np.column_stack([values, more])
            pg = np.column_stack([pg, frame.mass4.to_numpy()[:, None] * np.exp2(more)])
            names.extend(["F35/" + n for n in bank["names"].tolist()])
        family, nominee, root, authorized = (
            35,
            receipt35["nominee"],
            extension,
            extension_sha,
        )
    known = frame.mass8.notna().to_numpy()
    truth = np.log2(frame.mass8 / frame.mass4).to_numpy()
    error = np.abs(values - truth[:, None])
    absolute = np.abs(pg - frame.mass8.to_numpy()[:, None])
    out = {}
    for site, sf in frame.groupby("site", sort=True):
        site_mask = frame.site.to_numpy() == site
        for arm in ["all", *sorted(sf.drug.unique())]:
            mask = site_mask & (
                True if arm == "all" else (frame.drug.to_numpy() == arm)
            )
            idx = np.flatnonzero(known & mask)
            if not len(idx):
                continue
            block = frame.iloc[idx]
            dates, e = tables(block, error[idx])
            _, ap = tables(block, absolute[idx])
            summary = paired_gain(e, names.index(nominee), names, family)
            summary["date_mae"] = {
                d: dict(zip(names, col.tolist(), strict=True))
                for d, col in zip(dates, e, strict=True)
            }
            summary.update(
                issued=int(mask.sum()),
                observed=len(idx),
                dates=dates,
                after_field_end=int(frame.after_field_end[mask].sum()),
                ranking=sorted(
                    dict(zip(names, e.mean(0).tolist(), strict=True)).items(),
                    key=lambda z: z[1],
                ),
                pg_mae=dict(zip(names, ap.mean(0).tolist(), strict=True)),
            )
            out[f"{site}/{arm}"] = summary
    attr = (
        frame.assign(observed=known.astype(int))
        .groupby(["site", "date", "drug", "dose_uM", "well"], as_index=False)
        .agg(
            issued=("track_id", "size"),
            observed=("observed", "sum"),
            field_imaged=("field_imaged", "sum"),
            after_field_end=("after_field_end", "sum"),
        )
    )
    attr.to_csv(root / "held_attrition_by_well.csv", index=False)
    (root / "scores.json").write_text(
        json.dumps(
            {
                "seal_sha256": authorized,
                "outcome_sha256": receipt["outcomes_sha256"],
                "panels": out,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("authorized")
    p.add_argument("--extension", type=Path)
    p.add_argument("--extension-sha")
    a = p.parse_args()
    score(a.root, a.source, a.authorized, a.extension, a.extension_sha)
