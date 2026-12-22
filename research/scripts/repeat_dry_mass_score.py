"""Seal the complete dry-mass forecasts and quantify paired uncertainty over physical acquisitions."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_design import select_mixture
from repeat_dry_mass_forecast import physical_weights
from repeat_dry_mass_models import study_weights

STAGES = (
    "classical",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
    "chronos2",
    "chronos3",
)
CANDIDATE = "virtual_cell/calibrated_growth_velocity"
COMPONENTS = (
    "classical/full/ridge/16.0/residual",
    "tabicl/full/direct/median",
    "tabicl/full/residual/median",
)
ALPHA = 0.05 / (26 * 27)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def immutable(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("Existing scientific receipt differs")
    if not path.exists():
        path.write_text(text)


def seal(root, sites=("York", "Brno"), family=26, receipt="joint_seal.json"):
    rows = pd.read_csv(
        root / "model_rows.csv.gz", keep_default_na=False, float_precision="round_trip"
    )
    with np.load(root / "features.npz") as z:
        select = z["test"]
        known = z["train"]
        label = z["y"][known]
        ids = z["ids"][select]
        train_ids = z["ids"][known]
        last_mass = np.exp2(z["log_mass"][select, -1])
        if np.isfinite(z["y"][select]).any() or set(ids) & set(train_ids):
            raise ValueError("Held biological labels are visible")
    deps = [
        root / "features.npz",
        root / "model_rows.csv.gz",
        root / "plan.md",
        root / "model_provenance.json",
        root / "early_dynamics.json",
    ]
    manifest = json.loads((root / "model_provenance.json").read_text())
    for name, h in manifest["local_files"].items():
        p = root / name
        if digest(p) != h:
            raise ValueError("Original model code changed")
        deps.append(p)
    for name, h in manifest["input_files_relative_to_analyses"].items():
        if digest(root.parent / name) != h:
            raise ValueError("Altered external forecast source")
    registry = manifest["receiving_source_registries"]
    if set(registry) != set(sites) or manifest["family"] != family:
        raise ValueError("Incomplete receiving source identities")
    source_hashes = {
        site: manifest["input_files_relative_to_analyses"][filename]
        for site, filename in registry.items()
    }
    bank = {}
    oof = {}
    for task in STAGES:
        file = root / "parts" / (task + ".npz")
        with np.load(file) as z:
            p = z["values"]
            names = z["names"].tolist()
            if (
                not np.array_equal(ids, z["ids"])
                or len(set(names)) != len(names)
                or p.shape != (len(ids), len(names))
                or not np.isfinite(p).all()
            ):
                raise ValueError("Incomplete dry-mass bank " + task)
            bank.update({task + "/" + n: v for n, v in zip(names, p.T, strict=True)})
            if task in ("tabicl", "classical"):
                if not np.array_equal(train_ids, z["train_ids"]):
                    raise ValueError("Changed development cell set")
                oof.update(
                    {
                        task + "/" + n: v
                        for n, v in zip(z["oof_names"], z["oof"].T, strict=True)
                    }
                )
        deps.append(file)
    O = np.column_stack([oof[k] for k in COMPONENTS])
    ww = study_weights(rows[known].reset_index(drop=True))
    weights = select_mixture(label, O, ww)
    values = np.column_stack([bank[k] for k in COMPONENTS])
    bank[CANDIDATE] = values @ weights
    bank["mix/equal"] = values.mean(1)
    bank["mix/public_pair"] = values[:, 1:].mean(1)
    bank["mix/selected_component"] = values[:, np.argmin(ww @ abs(O - label[:, None]))]
    for prefix in ("no_harvard", "no_receiving_labels", "shape"):
        keys = [k.replace("/full/", "/" + prefix + "/") for k in COMPONENTS]
        bank["mix/" + prefix] = np.column_stack([bank[k] for k in keys]) @ weights
    methods = sorted(bank)
    record = {
        "family": family,
        "family_alpha": 0.05 / (family * (family + 1)),
        "nominee": CANDIDATE,
        "components": list(COMPONENTS),
        "source_registry_sha256": source_hashes,
        "weights": weights.tolist(),
        "component_oof_mae": (ww @ abs(O - label[:, None])).tolist(),
        "calibration_tracks": len(label),
        "forecast_banks_sha256": {},
    }
    field = np.column_stack([bank[k] for k in methods])
    for s in sites:
        mask = rows[select].study.eq(s).to_numpy()
        if not mask.any():
            raise ValueError("Missing receiving cohort")
        payload = {
            "ids": ids[mask],
            "names": np.asarray(methods),
            "values": field[mask],
            "late_mass_pg": last_mass[mask, None] * np.exp2(field[mask]),
        }
        if not np.isfinite(payload["late_mass_pg"]).all():
            raise ValueError("Nonfinite physical mass")
        path = root / (s + "_forecasts.npz")
        if path.exists():
            with np.load(path) as old:
                if any(not np.array_equal(v, old[k]) for k, v in payload.items()):
                    raise ValueError("Changed sealed physical forecasts")
        else:
            np.savez_compressed(path, **payload)
        record["forecast_banks_sha256"][s] = [path.name, digest(path)]
        deps.append(path)
    record["dependencies_sha256"] = {str(p.relative_to(root)): digest(p) for p in deps}
    if (root / "physical_cutoff.md").exists():
        for name in (
            "physical_cutoff.md",
            "chronology_validation.json",
            "chronology_provenance.json",
        ):
            record["dependencies_sha256"][name] = digest(root / name)
        if family == 26:
            old = (
                root.parent
                / "2026-12-07-repeat-dry-mass-treated"
                / "retrospective_bank.json"
            )
            record["completed_relative_window_bank"] = {
                "location": str(old.relative_to(root.parent)),
                "sha256": digest(old),
            }
    immutable(root / receipt, record)


def measurements(frame, targets):
    if targets.track_id.duplicated().any() or frame.track_id.duplicated().any():
        raise ValueError("Duplicate physical observation")
    y = targets.set_index("track_id").mass_at_4h.reindex(frame.track_id).to_numpy(float)
    ok = np.isfinite(y) & (y > 0)
    growth = np.full(len(y), np.nan)
    growth[ok] = np.log2(y[ok] / frame.mass4.to_numpy()[ok])
    return (
        growth,
        ok,
        {
            "issued": len(y),
            "observed_positive": int(ok.sum()),
            "missing": int((~np.isfinite(y)).sum()),
            "nonpositive": int((np.isfinite(y) & (y <= 0)).sum()),
        },
    )


def date_resamples(n):
    # All unordered count vectors, weighted by the number of ordered samples they represent.
    if not 1 <= n <= 12:
        raise ValueError("Exact date resampling exceeds the registered source capacity")
    size = math.comb(2 * n - 1, n - 1)
    counts = np.empty((size, n), dtype=np.int8)
    weights = np.empty(size, dtype=np.int64)
    combinations = itertools.combinations(range(2 * n - 1), n - 1)
    factorial = np.array([math.factorial(k) for k in range(n + 1)], dtype=np.int64)
    for start in range(0, size, 2048):
        batch = list(itertools.islice(combinations, 2048))
        splits = np.array(batch, dtype=int).reshape(len(batch), n - 1)
        local = (
            np.diff(
                np.c_[np.full(len(batch), -1), splits, np.full(len(batch), 2 * n - 1)],
                axis=1,
            )
            - 1
        )
        counts[start : start + len(batch)] = local
        weights[start : start + len(batch)] = math.factorial(n) // np.prod(
            factorial[local], axis=1
        )
    if weights.sum() != n**n:
        raise ValueError("Incomplete exact acquisition distribution")
    return counts, weights


def weighted_limits(values, weights, alpha):
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    i = np.searchsorted(cdf, cdf[-1] * np.array([alpha, 0.025, 0.975]), side="left")
    return dict(
        zip(
            ("lower_family", "lower95", "upper95"),
            values[order[i]].tolist(),
            strict=True,
        )
    )


def exact_date_margins(loss, candidate, alpha=ALPHA, distribution=None):
    n = len(loss)
    counts, weights = date_resamples(n) if distribution is None else distribution
    rivals = np.arange(loss.shape[1]) != candidate
    delta = (loss[:, rivals] - loss[:, candidate, None]) / n
    margin = np.empty(len(counts))
    for start in range(0, len(counts), 2048):
        batch = counts[start : start + 2048]
        margin[start : start + len(batch)] = (batch @ delta).min(1)
    return {
        "ordered_resamples": int(weights.sum()),
        "distinct_weights": len(weights),
        "min_margin": float(margin.min()),
        **weighted_limits(margin, weights, alpha),
        "probability_strict_positive": float(
            weights[margin > 1e-12].sum() / weights.sum()
        ),
    }


def paired_date_intervals(loss, names, candidate, alpha, distribution=None):
    n = len(loss)
    counts, weights = date_resamples(n) if distribution is None else distribution
    out = {}
    for i, name in enumerate(names):
        if i != candidate:
            diff = (loss[:, i] - loss[:, candidate]) / n
            margin = counts @ diff
            out[name] = {
                "margin": float(diff.sum()),
                **weighted_limits(margin, weights, alpha),
            }
    return out


def clustered_margins(frame, loss, candidate, draws, alpha):
    # Resample dates, wells inside each date and whole lineages within wells. Repeated
    # selections of a date are drawn independently from that date's nested bootstrap distribution.
    rng = np.random.default_rng(26027)
    pools = []
    for _, scope in frame.reset_index(drop=True).groupby("acquisition", sort=True):
        wells = []
        for _, w in scope.groupby("well", sort=True):
            groups = [loss[x.index].mean(0) for _, x in w.groupby("lineage", sort=True)]
            wells.append(np.stack(groups))
        selected = rng.integers(len(wells), size=(draws, len(wells)))
        pool = np.zeros((draws, loss.shape[1]))
        for j, groups in enumerate(wells):
            positions = np.where(selected == j)[0]
            for a in range(0, len(positions), 256):
                use = positions[a : a + 256]
                count = rng.multinomial(
                    len(groups), np.full(len(groups), 1 / len(groups)), len(use)
                )
                np.add.at(pool, use, (count @ groups) / (len(wells) * len(groups)))
        pools.append(pool)
    margin = np.zeros(draws)
    rivals = np.arange(loss.shape[1]) != candidate
    for start in range(0, draws, 256):
        n = min(256, draws - start)
        choices = rng.integers(len(pools), size=(n, len(pools)))
        outcome = np.zeros((n, loss.shape[1]))
        for j, p in enumerate(pools):
            idx = np.where(choices == j)[0]
            np.add.at(outcome, idx, p[rng.integers(draws, size=len(idx))] / len(pools))
        margin[start : start + n] = outcome[:, rivals].min(1) - outcome[:, candidate]
    return {
        "draws": draws,
        "lower_family": float(np.quantile(margin, alpha)),
        "lower95": float(np.quantile(margin, 0.025)),
        "upper95": float(np.quantile(margin, 0.975)),
    }


def evaluate(frame, truth, pred, names, nominee, alpha, nested):
    from repeat_dense_growth_independent import sign_sensitivity

    i = names.index(nominee)
    errors = abs(pred - truth[:, None])
    units = []
    for idx in frame.groupby("acquisition", sort=True).indices.values():
        units.append(physical_weights(frame.iloc[idx]) @ errors[idx])
    date_loss = np.stack(units)
    mean = date_loss.mean(0)
    others = np.arange(len(names)) != i
    best = np.flatnonzero(others)[np.argmin(mean[others])]
    out = {
        "rank": 1 + int(np.sum(mean < mean[i] - 1e-12)),
        "strongest": names[best],
        "candidate_mae": float(mean[i]),
        "strongest_mae": float(mean[best]),
        "margin": float(mean[best] - mean[i]),
        "mae_by_method": dict(zip(names, mean.tolist(), strict=True)),
        "bias_by_method": dict(
            zip(
                names,
                (physical_weights(frame) @ (pred - truth[:, None])).tolist(),
                strict=True,
            )
        ),
        "date_mae": dict(
            zip(sorted(frame.acquisition.unique()), date_loss.tolist(), strict=True)
        ),
    }
    if nested:
        distribution = date_resamples(len(date_loss))
        out["dates_exact"] = exact_date_margins(date_loss, i, alpha, distribution)
        out["paired_by_method"] = paired_date_intervals(
            date_loss, names, i, alpha, distribution
        )
        out["date_sign"] = sign_sensitivity(
            date_loss[:, others] - date_loss[:, i, None],
            list(np.asarray(names)[others]),
        )
        out["nested"] = clustered_margins(frame, errors, i, 6000, alpha)
        if out["dates_exact"]["lower_family"] > 0 and out["nested"]["lower_family"] > 0:
            out["nested"] = clustered_margins(frame, errors, i, 60000, alpha)
    return out


def panels(frame, family):
    same_line = (
        frame.line.str.upper()
        .str.replace(r"[^A-Z0-9]", "", regex=True)
        .eq("MDAMB231")
        .to_numpy()
    )
    all_rows = np.ones(len(frame), bool)
    masks = {
        "primary": same_line if family == 25 else all_rows,
        "all_eligible": all_rows,
    }
    if "first_hours" in frame and "origin_frame" in frame:
        # Brno's extracted feature axis is zero-based; York and Utah number their first images one.
        start = np.where(frame.study.eq("Brno"), 0.0, 1.0)
        masks["present_at_first_native_frame"] = (
            pd.to_numeric(frame.origin_frame, errors="coerce").to_numpy() == start
        )
    for key in ("line", "agent_name", "background"):
        if key in frame:
            for level in sorted(set(frame[key].dropna()) - {""}):
                masks[key + "/" + level] = frame[key].eq(level).to_numpy()
    return masks


def score(root, truths, receipt="joint_seal.json"):
    seal_path = root / receipt
    frozen = json.loads(seal_path.read_text())
    for name, h in frozen["dependencies_sha256"].items():
        if digest(root / name) != h:
            raise ValueError("A sealed forecast dependency changed")
    if set(truths) != set(frozen["forecast_banks_sha256"]):
        raise ValueError("Require the two registered independent receiving sites")
    rows = pd.read_csv(
        root / "model_rows.csv.gz", keep_default_na=False, float_precision="round_trip"
    )
    output = {
        "family": frozen["family"],
        "nominee": frozen["nominee"],
        "joint_sha256": digest(seal_path),
        "truth_sha256": {site: digest(path) for site, path in truths.items()},
        "sites": {},
    }
    for site, (file, h) in frozen["forecast_banks_sha256"].items():
        if digest(root / file) != h:
            raise ValueError("Issued numerical forecasts changed")
        frame = rows[rows.study.eq(site) & rows.role.ne("calibration")].reset_index(
            drop=True
        )
        targets = pd.read_csv(truths[site], float_precision="round_trip")
        growth, observed, coverage = measurements(frame, targets)
        with np.load(root / file) as z:
            if not np.array_equal(frame.track_id, z["ids"]):
                raise ValueError("Changed receiving track order")
            names = z["names"].tolist()
            predictions = z["values"]
            physical = z["late_mass_pg"]
        report = {"coverage": coverage, "method_order": names, "panels": {}}
        source_mass = (
            targets.set_index("track_id")
            .mass_at_4h.reindex(frame.track_id)
            .to_numpy(float)
        )
        for tag, mask in panels(frame, frozen["family"]).items():
            valid = mask & observed
            part = {"issued": int(mask.sum()), "observed": int(valid.sum())}
            if valid.any():
                local = frame[valid].reset_index(drop=True)
                w = physical_weights(local)
                part.update(
                    {
                        "acquisitions": local.acquisition.nunique(),
                        "wells": len(local[["acquisition", "well"]].drop_duplicates()),
                        "lineages": len(
                            local[["acquisition", "well", "lineage"]].drop_duplicates()
                        ),
                        "mass_loss_fraction": float(w @ (growth[valid] < 0)),
                    }
                )
                for k, truth, forecast in (
                    ("log2", growth[valid], predictions[valid]),
                    ("pg", source_mass[valid], physical[valid]),
                ):
                    if tag == "all_eligible" and np.array_equal(
                        mask, panels(frame, frozen["family"])["primary"]
                    ):
                        part[k] = {"same_as": "primary"}
                    else:
                        part[k] = evaluate(
                            local,
                            truth,
                            forecast,
                            names,
                            frozen["nominee"],
                            frozen["family_alpha"],
                            tag in ("primary", "all_eligible"),
                        )
                        bias = forecast[:, names.index(frozen["nominee"])] - truth
                        order = np.argsort(bias)
                        part[k]["candidate_weighted_median_bias"] = float(
                            bias[order[np.searchsorted(np.cumsum(w[order]), 0.5)]]
                        )
            report["panels"][tag] = part
        output["sites"][site] = report
    filename = (
        "retrospective_scores.json"
        if receipt == "retrospective_bank.json"
        else "scores.json"
    )
    immutable(root / filename, output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--family", type=int, default=26)
    p.add_argument("--sites", nargs="+", default=["York", "Brno"])
    p.add_argument("--outcomes", nargs="+", type=Path)
    a = p.parse_args()
    if a.outcomes:
        score(a.root, dict(zip(a.sites, a.outcomes, strict=True)))
    else:
        seal(a.root, a.sites, a.family)
