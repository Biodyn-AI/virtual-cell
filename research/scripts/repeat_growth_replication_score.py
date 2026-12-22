"""Paired physical-run, well and compound comparisons for the replicated-count studies."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth_score import run_targets
from repeat_sparse_growth_seal import KEYS, sha

TAIL = 0.05 / (21 * 22)


def grouped_truth(physical):
    cols = list(KEYS)
    g = physical.groupby(cols, as_index=False, sort=False).agg(
        count48=("count48", "mean"),
        count72=("count72", "mean"),
        cohort=("cohort", "first"),
        rows=("count72", "size"),
        observed_rows=("count72", "count"),
    )
    g["observed"] = np.log2((g.count72 + 1) / (g.count48 + 1))
    return g


def group_weights(groups, wp, wd):
    """Retain dose curves and equally weight the selected drugs within each selected plate."""
    plates, p = np.unique(groups.plate, return_inverse=True)
    drugs, d = np.unique(groups.drug, return_inverse=True)
    freq = np.zeros((len(plates), len(drugs)), int)
    np.add.at(freq, (p, d), 1)
    available = freq > 0
    active_drugs = wd @ available.T
    units = wp * (active_drugs > 0)
    denomin = units.sum(1)
    weights = units[:, p] * wd[:, d]
    divisors = denomin[:, None] * active_drugs[:, p] * freq[p, d]
    weights = np.divide(
        weights, divisors, out=np.zeros_like(weights, float), where=divisors > 0
    )
    weights[denomin == 0] = np.nan
    return weights


def supported_weights(groups, wp, wd, supported):
    """Renormalize equally across measured doses when a physical resample loses a measurement."""
    initial = group_weights(groups, wp, wd)
    if supported.all():
        return initial
    unit_names = np.unique(groups.plate)
    drug_names = np.unique(groups.drug)
    for pattern in np.unique(supported[~supported.all(1)], axis=0):
        draws = np.all(supported == pattern, axis=1)
        if not pattern.any():
            initial[draws] = np.nan
            continue
        sub = groups[pattern]
        selected_units = np.isin(unit_names, sub.plate.unique())
        selected_drugs = np.isin(drug_names, sub.drug.unique())
        initial[draws] = 0
        initial[np.ix_(draws, pattern)] = group_weights(
            sub, wp[draws][:, selected_units], wd[draws][:, selected_drugs]
        )
    return initial


def paired_summary(names, nominee, point, draws):
    i = names.index(nominee)
    idx = np.flatnonzero(np.arange(len(names)) != i)
    best = int(idx[np.argmin(point[idx])])
    good = np.isfinite(draws).all(1)
    batch = draws[good]
    if not len(batch):
        raise ValueError("No estimable bootstrap samples")
    delta = batch - batch[:, i, None]
    gain = delta[:, idx].min(1)
    ci = np.quantile(delta, [0.025, 0.975], axis=0).T
    return {
        "rank": int(1 + (point < point[i] - 1e-12).sum()),
        "tied_best_rank": int(np.isclose(point, point.min(), atol=1e-12, rtol=0).sum()),
        "methods": len(names),
        "mae": float(point[i]),
        "best_rival": names[best],
        "best_rival_mae": float(point[best]),
        "gain": float(point[best] - point[i]),
        "gain_interval_95": np.quantile(gain, [0.025, 0.975]).tolist(),
        "lower_adjusted": float(np.quantile(gain, TAIL)),
        "effective_draws": len(batch),
        "empty_draws": int((~good).sum()),
        "scores": {
            n: {
                "mae": float(point[j]),
                "paired_gain": float(point[j] - point[i]),
                "paired_interval_95": ci[j].tolist(),
            }
            for j, n in enumerate(names)
        },
    }


def physical_protocol(groups, physical):
    """Separate measured replicate structure before any resampling."""
    g = groups.reset_index(drop=True).copy()
    g["group"] = np.arange(len(g))
    raw = physical.merge(
        g[[*KEYS, "group"]], on=list(KEYS), how="inner", validate="many_to_one"
    )
    original = g.cohort.eq("Nyman original").to_numpy()
    single = g.site.eq("Penn").to_numpy()
    run_fixed = run_paired = None
    if original.any():
        subset = raw[raw.cohort == "Nyman original"].copy()
        ids = np.flatnonzero(original)
        rel = {v: i for i, v in enumerate(ids)}
        subset["group"] = subset.group.map(rel)
        n = subset.acquisition.nunique()
        if n != 3:
            raise ValueError("Expected three Nyman original biological runs")
        seq = np.array(list(itertools.product(range(n), repeat=n)))
        multiplicity = np.stack([(seq == i).sum(1) for i in range(n)], 1)
        run_fixed, run_paired = run_targets(
            subset, g.count48.to_numpy()[ids], multiplicity
        )
    # Technical wells define a conditional measurement uncertainty within the one Penn acquisition.
    wells = {
        j: raw.loc[
            (raw.group == j) & raw.count72.notna(), ["count48", "count72"]
        ].to_numpy(float)
        for j in np.flatnonzero(single)
    }
    return original, run_fixed, run_paired, wells


def compare(names, nominee, pred, groups, physical, draws, seed):
    g = groups.reset_index(drop=True)
    units = sorted(set(g.plate))
    drugs = sorted(set(g.drug))
    n = len(g)
    point_weights = group_weights(
        g, np.ones((1, len(units)), int), np.ones((1, len(drugs)), int)
    )[0]
    target = g.observed.to_numpy()
    loss = abs(target[:, None] - pred)
    point = point_weights @ loss
    orig, run_fixed, run_paired, wells = physical_protocol(g, physical)
    rng = np.random.default_rng(seed)
    estimates = []
    paired = []
    # Distinct protocols remain represented by their original number of plates in every draw.
    cohort_plates = [
        np.array([units.index(v) for v in sorted(set(sub.plate))])
        for _, sub in g.groupby("cohort")
    ]
    for start in range(0, draws, 256):
        count = min(256, draws - start)
        wd = rng.multinomial(len(drugs), np.full(len(drugs), 1 / len(drugs)), count)
        wp = np.zeros((count, len(units)), int)
        for indices in cohort_plates:
            wp[:, indices] = rng.multinomial(
                len(indices), np.full(len(indices), 1 / len(indices)), count
            )
        y = np.broadcast_to(target, (count, n)).copy()
        denom_y = y.copy()
        variable = orig.copy()
        if orig.any():
            sampled = rng.integers(len(run_fixed), size=count)
            y[:, orig] = run_fixed[sampled]
            denom_y[:, orig] = run_paired[sampled]
        for j, samples in wells.items():
            idx = rng.integers(len(samples), size=(count, len(samples)))
            early = samples[idx, 0].mean(1)
            later = samples[idx, 1].mean(1)
            y[:, j] = np.log2((later + 1) / (g.count48.iloc[j] + 1))
            denom_y[:, j] = np.log2((later + 1) / (early + 1))
            variable[j] = True
        w = supported_weights(g, wp, wd, np.isfinite(y))
        stable = w[:, ~variable] @ loss[~variable]
        for target_draws, dest in [(y, estimates), (denom_y, paired)]:
            if variable.any():
                errors = np.nan_to_num(
                    abs(target_draws[:, variable, None] - pred[None, variable, :])
                )
                v = stable + np.einsum("ij,ijk->ik", w[:, variable], errors)
            else:
                v = stable
            dest.append(v)
    samples = np.concatenate(estimates)
    out = paired_summary(names, nominee, point, samples)
    selected = names.index(nominee)
    equal = np.all(np.abs(pred - pred[:, selected, None]) <= 1e-12, axis=0)
    out["identical_forecast_methods"] = [
        k for k, same in zip(names, equal, strict=True) if same and k != nominee
    ]
    distinct = ~equal
    distinct[selected] = True
    if equal.sum() > 1 and distinct.sum() > 1:
        kept = [k for k, retain in zip(names, distinct, strict=True) if retain]
        out["strongest_distinct_forecast"] = paired_summary(
            kept, nominee, point[distinct], samples[:, distinct]
        )
    out["paired_denominator"] = paired_summary(
        names, nominee, point, np.concatenate(paired)
    )
    out["groups"] = n
    out["cohorts"] = dict(g.cohort.value_counts().items())
    out["cohorts"] = {str(k): int(v) for k, v in out["cohorts"].items()}
    if orig.all():
        exact_weights = supported_weights(
            g,
            np.ones((len(run_fixed), len(units)), int),
            np.ones((len(run_fixed), len(drugs)), int),
            np.isfinite(run_fixed),
        )
        run_scores = np.einsum(
            "ij,ijk->ik",
            exact_weights,
            np.nan_to_num(abs(run_fixed[:, :, None] - pred[None, :, :])),
        )
        out["exact_physical_runs_conditional_on_drugs"] = paired_summary(
            names, nominee, point, run_scores
        )
    return out


def evaluate(root, source, draws, seed):
    seal = json.loads((root / "f21_joint_numeric_seal.json").read_text())
    released = json.loads((source / "f21_physical_release.json").read_text())
    if released["joint_forecast_sha256"] != sha(
        root / "f21_joint_numeric_seal.json"
    ) or released["late"] != sha(source / "late_nuclear_counts.csv"):
        raise ValueError("Invalid physical release")
    for f, h in seal["files"].items():
        if sha(root / f) != h:
            raise ValueError("Changed frozen file: " + f)
    raw = pd.read_csv(
        source / "late_nuclear_counts.csv",
        float_precision="round_trip",
        dtype={k: str for k in (*KEYS[:-1], "well", "acquisition")},
    )
    groups = grouped_truth(raw)
    with np.load(root / "all_methods.npz") as z:
        roster = pd.DataFrame({k: z[k] for k in KEYS}).merge(
            groups, on=list(KEYS), how="left", validate="one_to_one"
        )
        bank = z["values"].T
        names = z["names"].tolist()
    if roster.rows.isna().any():
        raise ValueError("Forecast roster differs from source")
    nominee = seal["nominee"]
    idx = names.index(nominee)
    reports = {}
    for site in ("Nyman", "Penn"):
        gmask = roster.site.eq(site) & np.isfinite(roster.observed)
        g = roster[gmask].reset_index(drop=True)
        predictions = bank[gmask]
        subsets = {"all": np.ones(len(g), bool)}
        if site == "Nyman":
            for cohort in sorted(set(g.cohort)):
                subsets[cohort] = g.cohort.eq(cohort).to_numpy()
        else:
            subsets["documented pictilisib unit"] = (
                g.drug.str.casefold().eq("pictilisib").to_numpy()
            )
        site_report = {}
        for label, take in subsets.items():
            if not take.any():
                raise ValueError("Missing prespecified panel: " + label)
            predictions_here = predictions[take]
            groups_here = g[take].reset_index(drop=True)
            cover = np.isfinite(predictions_here).sum(0)
            full = cover == take.sum()
            if not full[idx]:
                raise ValueError("Incomplete selected model")

            def panel(m, r, predictions_here=predictions_here, groups_here=groups_here):
                cols = np.flatnonzero(m)
                return compare(
                    [names[k] for k in cols],
                    nominee,
                    predictions_here[r][:, cols],
                    groups_here[r],
                    raw,
                    draws,
                    seed,
                )

            out = panel(full, np.ones(take.sum(), bool))
            out["coverage"] = dict(zip(names, cover.tolist()))
            out["partial_method_comparisons"] = {}
            for j in np.flatnonzero((~full) & (cover > 0)):
                out["partial_method_comparisons"][names[j]] = panel(
                    np.isin(np.arange(len(names)), [idx, j]),
                    np.isfinite(predictions_here[:, j]),
                )
            common = np.isfinite(predictions_here[:, cover > 0]).all(1)
            if (not full.all()) and common.any():
                out["all_available_methods_common"] = panel(cover > 0, common)
            out["issued_groups"] = (
                int((roster.site == site).sum()) if label == "all" else len(groups_here)
            )
            # Omit an acquisition or whole drug while retaining every measurement in the other units.
            out["omit"] = {}
            for col in ("plate", "drug"):
                for val in groups_here[col].unique():
                    keep = groups_here[col].ne(val)
                    if not keep.any():
                        continue
                    sub = groups_here[keep]
                    one = group_weights(
                        sub,
                        np.ones((1, sub.plate.nunique()), int),
                        np.ones((1, sub.drug.nunique()), int),
                    )[0]
                    vals = one @ abs(
                        predictions_here[keep][:, full]
                        - sub.observed.to_numpy()[:, None]
                    )
                    nn = [names[k] for k in np.flatnonzero(full)]
                    out["omit"][col + "/" + str(val)] = {
                        k: float(v) for k, v in zip(nn, vals)
                    }
            site_report[label] = out
        reports[site] = site_report
    save_immutable(
        root / "scores.json",
        {
            "nominee": nominee,
            "one_sided_alpha": TAIL,
            "draws": draws,
            "seed": seed,
            "sites": reports,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--draws", type=int, default=60000)
    p.add_argument("--seed", type=int, default=210721)
    a = p.parse_args()
    evaluate(a.root, a.source, a.draws, a.seed)
