"""Score frozen 72-hour nuclear count forecasts across physical runs and compounds."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth_seal import KEYS, sha, weighted_mae

ALPHA = 0.05 / (20 * 21)


def panel_cells(loss, plate, drug):
    """Average available doses before drawing plates and compounds."""
    units, unit = np.unique(plate, return_inverse=True)
    names, chem = np.unique(drug, return_inverse=True)
    sums = np.zeros((len(units), len(names), loss.shape[1]))
    counts = np.zeros(sums.shape[:2], dtype=int)
    np.add.at(sums, (unit, chem), loss)
    np.add.at(counts, (unit, chem), 1)
    return np.divide(
        sums,
        counts[:, :, None],
        out=np.full_like(sums, np.nan),
        where=counts[:, :, None] > 0,
    )


def crossed_means(cube, physical_counts, drug_counts):
    """Renormalize over the observed plate/compound intersections in each draw."""
    available = np.isfinite(cube[:, :, 0])
    intersections = drug_counts @ available.T
    units = physical_counts * (intersections > 0)
    weights = np.divide(
        units,
        intersections,
        where=intersections > 0,
        out=np.zeros_like(intersections, dtype=float),
    )
    mixture = (weights[:, :, None] * drug_counts[:, None, :]).reshape(len(units), -1)
    sums = mixture @ np.nan_to_num(cube).reshape(-1, cube.shape[2])
    total = units.sum(1, keepdims=True)
    return np.divide(sums, total, where=total > 0, out=np.full_like(sums, np.nan))


def run_targets(physical, issued48, counts):
    """Rebuild dose-group means from the jointly sampled experimental runs."""
    ordered = np.arange(len(issued48))
    matrices = []
    for field in ("count48", "count72"):
        mats = physical.pivot(
            index="acquisition", columns="group", values=field
        ).sort_index()
        matrices.append(mats.reindex(columns=ordered).to_numpy(float))
    early, late = matrices

    def sampled(matrix):
        n = counts @ np.isfinite(matrix)
        return np.divide(
            counts @ np.nan_to_num(matrix), n, where=n > 0, out=np.full(n.shape, np.nan)
        )

    future = sampled(late)
    return np.log2((future + 1) / (issued48 + 1)), np.log2(
        (future + 1) / (sampled(early) + 1)
    )


def summarize(names, nominee, point, draws):
    i = names.index(nominee)
    rival = np.array([j for j in range(len(names)) if j != i])
    best = rival[np.argmin(point[rival])]
    draws = draws[np.isfinite(draws).all(1)]
    gain = draws[:, rival].min(1) - draws[:, i]
    bounds = np.quantile(gain, [ALPHA, 0.025, 0.975])
    comparisons = draws - draws[:, i, None]
    intervals = np.quantile(comparisons, [0.025, 0.975], axis=0).T
    return {
        "nominee": nominee,
        "rank": int(1 + (point < point[i]).sum()),
        "methods": len(names),
        "mae": float(point[i]),
        "best_rival": names[best],
        "best_rival_mae": float(point[best]),
        "gain": float(point[best] - point[i]),
        "gain_lower_adjusted": float(bounds[0]),
        "gain_interval_95": bounds[1:].tolist(),
        "draws": len(draws),
        "all_methods": {
            k: {
                "mae": float(point[j]),
                "paired_gain": float(point[j] - point[i]),
                "paired_interval_95": intervals[j].tolist(),
            }
            for j, k in enumerate(names)
        },
    }


def point_panel(names, nominee, forecasts, observed, groups):
    losses = np.abs(forecasts - observed[:, None])
    scores = weighted_mae(losses, groups.plate.to_numpy(), groups.drug.to_numpy())
    return {
        "groups": len(groups),
        "mae": dict(zip(names, scores.tolist())),
        "nominee": nominee,
        "rank": int(1 + (scores < scores[names.index(nominee)]).sum()),
    }


def score_panel(names, nominee, forecasts, physical, groups, draws, seed):
    groups = groups.reset_index(drop=True).copy()
    groups["group"] = np.arange(len(groups))
    runs = physical.merge(
        groups[list(KEYS) + ["group"]],
        on=list(KEYS),
        how="inner",
        validate="many_to_one",
    )
    observed = groups.observed.to_numpy()
    units, drugs = groups.plate.to_numpy(), groups.drug.to_numpy()
    losses = np.abs(forecasts - observed[:, None])
    point = weighted_mae(losses, units, drugs)
    strips = {}
    for k in ("line", "plate", "drug"):
        for label in sorted(set(groups[k])):
            match = (groups[k] == label).to_numpy()
            if match.any():
                strips[f"{k}/{label}"] = point_panel(
                    names, nominee, forecasts[match], observed[match], groups[match]
                )
    meta = {}
    if groups.site.iloc[0] == "Oregon":
        cube = panel_cells(losses, units, drugs)
        nu, nc = cube.shape[:2]
        rng = np.random.default_rng(seed)
        batches = []
        for start in range(0, draws, 256):
            size = min(256, draws - start)
            wc = rng.multinomial(nc, np.full(nc, 1 / nc), size)
            wu = rng.multinomial(nu, np.full(nu, 1 / nu), size)
            batches.append(crossed_means(cube, wu, wc))
        scores = np.concatenate(batches)
        meta["empty_draws"] = int((~np.isfinite(scores[:, 0])).sum())
        for field in ("plate", "drug"):
            for label in sorted(set(groups[field])):
                keep = (groups[field] != label).to_numpy()
                if keep.any():
                    strips[f"omit_{field}/{label}"] = point_panel(
                        names, nominee, forecasts[keep], observed[keep], groups[keep]
                    )
        for label in ("MD00801", "2101301"):
            if label not in set(units) and len(set(units)) == 16:
                raise ValueError(f"Prespecified omission unavailable: {label}")
    else:
        acquisitions = sorted(set(runs.acquisition))
        n = len(acquisitions)
        if n != 4:
            raise ValueError("Expected four physical experiments")
        sequences = np.array(list(itertools.product(range(n), repeat=n)))
        multiplicities = np.stack([(sequences == i).sum(1) for i in range(n)], 1)
        remove = np.ones((n, n), dtype=int) - np.eye(n, dtype=int)
        fixed, paired = run_targets(
            runs,
            groups.count48.to_numpy(),
            np.vstack((multiplicities, remove, np.eye(n, dtype=int))),
        )

        def evaluate(target):
            mask = np.isfinite(target)
            if not mask.any():
                return np.full(len(names), np.nan)
            return weighted_mae(
                np.abs(forecasts[mask] - target[mask, None]), units[mask], drugs[mask]
            )

        scores = np.stack([evaluate(v) for v in fixed[: len(sequences)]])
        sensitivity = np.stack([evaluate(v) for v in paired[: len(sequences)]])
        meta["paired_denominator"] = summarize(names, nominee, point, sensitivity)
        meta["physical_experiments"] = acquisitions
        meta["tested_resamples"] = len(sequences)
        meta["min_groups_in_resample"] = int(
            np.isfinite(fixed[: len(sequences)]).sum(1).min()
        )
        for label, values in zip(
            acquisitions, fixed[len(sequences) : len(sequences) + n], strict=True
        ):
            scored = evaluate(values)
            strips["omit_run/" + label] = {
                "mae": dict(zip(names, scored.tolist())),
                "rank": int(1 + (scored < scored[names.index(nominee)]).sum()),
            }
        for label, values in zip(acquisitions, fixed[-n:], strict=True):
            scored = evaluate(values)
            strips["single_run/" + label] = {
                "mae": dict(zip(names, scored.tolist())),
                "rank": int(1 + (scored < scored[names.index(nominee)]).sum()),
            }
    out = summarize(names, nominee, point, scores)
    return dict(
        **out, groups=len(groups), physical_rows=len(runs), descriptive=strips, **meta
    )


def score(root, source, draws, seed):
    receipt = json.loads((root / "f20_joint_numeric_seal.json").read_text())
    released = json.loads((source / "f20_physical_release.json").read_text())
    for name, value in receipt["files"].items():
        if sha(root / name) != value:
            raise ValueError("Frozen bank changed: " + name)
    if (
        released["joint_forecast_sha256"] != sha(root / "f20_joint_numeric_seal.json")
        or released["late"] != sha(source / "late_nuclear_counts.csv")
        or released["early"] != receipt["early_sha256"]
    ):
        raise ValueError("Unverified outcome release")
    p = pd.read_csv(
        source / "late_nuclear_counts.csv",
        float_precision="round_trip",
        dtype={k: str for k in (*KEYS[:-1], "acquisition", "well", "fields")},
    )
    if p.duplicated([*KEYS, "acquisition", "well"]).any():
        raise ValueError("Duplicate physical observation")
    grouped = p.groupby(list(KEYS), sort=False, as_index=False).agg(
        count48=("count48", "mean"),
        count72=("count72", "mean"),
        physical_n=("count72", "size"),
        measured=("count72", "count"),
        temperature=("temperature_c", "first"),
        background=("calcitriol_nM", "first"),
    )
    nominee = receipt["nominee"]
    with np.load(root / "all_methods.npz") as z:
        names = z["names"].tolist()
        preds = z["values"].T
        roster = pd.DataFrame({k: z[k] for k in KEYS}).merge(
            grouped, on=list(KEYS), how="left", validate="one_to_one", sort=False
        )
    if roster.physical_n.isna().any():
        raise ValueError("Unknown issued group")
    roster["observed"] = np.log2((roster.count72 + 1) / (roster.count48 + 1))
    output = {}
    for site in ("Kraków", "Oregon"):
        selected = (roster.site == site).to_numpy() & np.isfinite(roster.observed)
        matrix = preds[selected]
        info = roster[selected].reset_index(drop=True)
        physical = p[p.site == site]
        coverage = np.isfinite(matrix).sum(0)
        full = coverage == len(info)

        def panel(methods, keep, matrix=matrix, physical=physical, info=info):
            ids = np.flatnonzero(methods)
            return score_panel(
                [names[i] for i in ids],
                nominee,
                matrix[keep][:, ids],
                physical,
                info[keep],
                draws,
                seed,
            )

        all_groups = np.ones(len(info), bool)
        nidx = names.index(nominee)
        if not full[nidx]:
            raise ValueError("Nominated forecast missing")
        out = panel(full, all_groups)
        out["coverage"] = dict(zip(names, coverage.tolist()))
        out["eligible"] = int((roster.site == site).sum())
        out["partially_observed_groups"] = int((info.measured < info.physical_n).sum())
        out["partial_method_comparisons"] = {}
        for j in np.flatnonzero(~full & (coverage > 0)):
            take = np.isfinite(matrix[:, j])
            ids = np.isin(np.arange(len(names)), [nidx, j])
            out["partial_method_comparisons"][names[j]] = panel(ids, take)
        common = np.isfinite(matrix[:, coverage > 0]).all(1)
        if not full.all() and common.any():
            out["all_method_common"] = panel(coverage > 0, common)
        if site == "Oregon":
            gem = info.drug.str.casefold().eq("gemcitabine").to_numpy()
            out["common_gemcitabine"] = panel(full, gem)
        else:
            standard = (info.temperature.eq(37) & info.background.eq(0)).to_numpy()
            if not standard.any():
                raise ValueError("Missing standard Kraków context")
            out["physiological_no_calcitriol"] = panel(full, standard)
        output[site] = out
    save_immutable(
        root / "scores.json",
        {
            "nominee": nominee,
            "one_sided_alpha": ALPHA,
            "random_seed": seed,
            "requested_oregon_draws": draws,
            "sites": output,
            "release_sha256": sha(source / "f20_physical_release.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--draws", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    score(args.root, args.source, args.draws, args.seed)
