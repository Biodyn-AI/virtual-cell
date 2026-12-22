"""Joint issue and acquisition-level inference for untreated nuclear-count forecasts."""

import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

from repeat_dense_growth_seal import combine
from repeat_density_growth_fit import SITES
from repeat_density_growth_source import digest, save

NOMINEES = ("fusion/landmark/0.75", "reliability/group/0.25")
ALPHA = 0.05 / (28 * 29 * 2)


def json_bytes(record):
    return (
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


def seal(stage):
    g = pd.read_csv(stage / "early_physical.csv")
    identifiers = g.group_id.to_numpy(str)
    queries = pd.Index(identifiers)
    references = [
        stage / p
        for p in (
            "plan.md",
            "early_physical.csv",
            "early_registry.json",
            "source/origins.json",
            "development/groups.csv.gz",
            "development/numerical.csv.gz",
        )
    ]
    references += sorted((stage / "features").glob("*.npz"))
    complete = {}
    for fold, site in SITES.items():
        ids, methods, sources = combine(stage, fold, True)
        physical = stage / "parts" / (fold + "_density.npz")
        with np.load(physical) as z:
            order = pd.Index(z["ids"].astype(str)).get_indexer(ids)
            if (order < 0).any() or set(methods) & set(z["names"]):
                raise ValueError("Density competitor rows or method names differ")
            methods.update(dict(zip(z["names"].tolist(), z["values"][order].T)))
        idx = queries.get_indexer(ids)
        if (
            (idx < 0).any()
            or set(g.site.iloc[idx]) != {site}
            or len(idx) != sum(g.site == site)
        ):
            raise ValueError("Incomplete physical cohort")
        if complete and set(complete) != set(methods):
            raise ValueError("Unequal comparator fields")
        for label, y in methods.items():
            complete.setdefault(label, np.full(len(g), np.nan))[idx] = y
        references.extend([*sources, physical])
    names = sorted(complete)
    predictions = np.array([complete[n] for n in names])
    if not np.isfinite(predictions).all() or not set(NOMINEES) <= set(names):
        raise ValueError("Missing complete numeric study")
    corrected = np.maximum(predictions, -np.log2(g.count48.to_numpy() + 1)[None])
    counts = np.maximum(0, (g.count48.to_numpy() + 1) * np.exp2(corrected) - 1)
    file = stage / "forecasts.npz"
    arrays = dict(
        names=np.asarray(names), group_id=identifiers, values=corrected, counts=counts
    )
    if file.exists():
        with np.load(file) as old:
            if any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise ValueError("An existing joint forecast would change")
    else:
        np.savez_compressed(file, **arrays)
    refs = {str(f.relative_to(stage)): digest(f) for f in [*references, file]}
    code = stage / "frozen_code"
    if not (code / "repeat_density_growth_source.py").exists():
        raise ValueError("Frozen experiment code is missing")
    refs.update(
        {str(f.relative_to(stage)): digest(f) for f in sorted(code.glob("*.py"))}
    )
    for p in (
        stage / "prior_model_provenance.json",
        stage / "historical_dependency.json",
    ):
        refs[str(p.relative_to(stage))] = digest(p)
    info = {
        "nominees": list(NOMINEES),
        "groups": len(g),
        "models": len(names),
        "files": dict(sorted(refs.items())),
        "adjusted_tail": ALPHA,
        "native_pharmacodynamics": "No positive dose in either untreated cohort.",
    }
    save(stage / "joint_numeric_seal.json", json_bytes(info))
    return info


def acquisition_losses(frame, errors):
    values = pd.DataFrame(errors)
    for key in ("acquisition", "plate", "state"):
        values[key] = frame[key].to_numpy()
    stratified = values.groupby(["acquisition", "plate", "state"]).mean()
    date = (
        stratified.groupby(["acquisition", "plate"])
        .mean()
        .groupby("acquisition")
        .mean()
    )
    return date.index.tolist(), date.to_numpy()


def paired_margins(per_date, nominee, competitors):
    count = len(per_date)
    if count**count <= 200_000:
        draws = np.array(list(itertools.product(range(count), repeat=count)), dtype=int)
    else:
        draws = np.random.default_rng(280723).integers(count, size=(200_000, count))
    margins = []
    for ix in range(0, len(draws), 512):
        point = per_date[draws[ix : ix + 512]].mean(axis=1)
        margins.append(point[:, competitors].min(axis=1) - point[:, nominee])
    return np.concatenate(margins)


def summary(sample):
    bounds = np.quantile(sample, (ALPHA, 0.025, 0.5, 0.975), method="inverted_cdf")
    return dict(
        zip(("adjusted_lower", "lower95", "median", "upper95"), map(float, bounds)),
        draws=len(sample),
    )


def well_draws(g, errors, n=10000):
    # Hold the enrolled physical dates, plates and seed conditions fixed. Only wells
    # within each stratum vary. These draws are a conditional precision sensitivity.
    rng = np.random.default_rng(280724)
    strata = g.groupby(["acquisition", "plate", "state"]).indices
    site_counts = {
        d: g.loc[g.acquisition.eq(d), "plate"].nunique() for d in g.acquisition.unique()
    }
    state_counts = g.groupby(["acquisition", "plate"]).state.nunique()
    nlabs = g.acquisition.nunique()
    for begin in range(0, n, 128):
        batch = min(128, n - begin)
        w = np.zeros((batch, len(g)))
        for (day, plate, state), idx in strata.items():
            size = len(idx)
            freq = rng.multinomial(size, np.ones(size) / size, size=batch)
            w[:, idx] = freq / (
                size * nlabs * site_counts[day] * state_counts.loc[(day, plate)]
            )
        yield w @ errors


def evaluate(g, truth, pred, names):
    error = abs(pred.T - truth[:, None])
    dates, per_date = acquisition_losses(g, error)
    points = per_date.mean(axis=0)
    point_order = np.argsort(points, kind="stable")
    output = {
        "ranking": [{"name": names[k], "mae": float(points[k])} for k in point_order],
        "dates": dates,
        "nominees": {},
    }
    rivals = {}
    for nominee in NOMINEES:
        j = names.index(nominee)
        others = np.arange(len(names)) != j
        distinct = ~np.isclose(pred, pred[j], rtol=0, atol=1e-12).all(axis=1)
        best = min((k for k in point_order if k != j), key=points.__getitem__)
        all_margins = paired_margins(per_date, j, others)
        without = []
        if len(dates) > 1:
            for i, d in enumerate(dates):
                remaining = np.delete(per_date, i, axis=0).mean(axis=0)
                without.append(
                    {
                        "omitted": d,
                        "advantage": float(remaining[others].min() - remaining[j]),
                    }
                )
        item = {
            "best_rival": names[best],
            "point_advantage": float(points[best] - points[j]),
            "rank": 1 + int((points < points[j]).sum()),
            "mae": float(points[j]),
            "paired_all": summary(all_margins),
            "identical": [names[k] for k in np.flatnonzero(others & ~distinct)],
            "paired_distinct": (
                summary(paired_margins(per_date, j, distinct))
                if distinct.any()
                else None
            ),
            "leave_one_date_out": without,
            "by_date": {
                d: {
                    "mae": float(p[j]),
                    "best_rival": names[np.flatnonzero(others)[np.argmin(p[others])]],
                    "advantage": float(p[others].min() - p[j]),
                }
                for d, p in zip(dates, per_date)
            },
        }
        output["nominees"][nominee] = item
        rivals[nominee] = []
    for point in well_draws(g, error):
        for name, acc in rivals.items():
            j = names.index(name)
            others = np.arange(len(names)) != j
            acc.append(point[:, others].min(axis=1) - point[:, j])
    for name in rivals:
        output["nominees"][name]["within_physical_date_sensitivity"] = summary(
            np.concatenate(rivals[name])
        )
    return output


def both_labs_win(outcomes, nominee):
    """Treat forecasts equal to the registered precision as tied, including roundoff."""
    if set(outcomes) != set(SITES.values()):
        return False
    comparisons = [
        site["log_change"]["nominees"][nominee] for site in outcomes.values()
    ]
    return all(
        not row["identical"] and row["paired_all"]["adjusted_lower"] > 0
        for row in comparisons
    )


def score(stage):
    source = json.loads((stage / "physical_release.json").read_text())
    if (
        digest(stage / "joint_numeric_seal.json") != source["joint_sha256"]
        or digest(stage / "physical_truth.csv") != source["truth_sha256"]
    ):
        raise ValueError("Physical truth release differs from sealed study")
    g = pd.read_csv(stage / "early_physical.csv").merge(
        pd.read_csv(stage / "physical_truth.csv"), on="group_id", validate="one_to_one"
    )
    with np.load(stage / "forecasts.npz") as z:
        names = z["names"].tolist()
        if z["group_id"].tolist() != g.group_id.tolist():
            raise ValueError("Physical score order changed")
        forecast = {k: z[k] for k in ("values", "counts")}
    outcomes = {}
    for site, part in g.groupby("site", sort=False):
        tested = part[part.count72.notna()]
        idx = tested.index.to_numpy()
        local = tested.reset_index(drop=True)
        late = local.count72.to_numpy()
        change = np.log2((late + 1) / (local.count48.to_numpy() + 1))
        outputs = {
            "eligible": len(part),
            "measured": len(local),
            "zeros72": int(np.sum(late == 0)),
        }
        for scale, values, truth in (
            ("log_change", "values", change),
            ("absolute_count", "counts", late),
        ):
            outputs[scale] = evaluate(local, truth, forecast[values][:, idx], names)
        peers = np.full(len(local), np.nan)
        for (day, plate, condition), members in local.groupby(
            ["acquisition", "plate", "state"]
        ).indices.items():
            if condition != "density-unreported" and len(members) > 1:
                # All ordered physical pairs, preserving the same experimental starting density.
                differences = np.abs(change[members, None] - change[members][None, :])
                peers[members] = differences.sum(axis=1) / (len(members) - 1)
        ok = np.isfinite(peers)
        outputs["experimental_peer_log_change"] = {
            "covered": int(ok.sum()),
            "uses_held_peer_measurements": True,
            "mean_absolute_pair_difference": (
                float(acquisition_losses(local[ok], peers[ok, None])[1].mean())
                if ok.any()
                else None
            ),
        }
        outcomes[site] = outputs
    decision = {name: both_labs_win(outcomes, name) for name in NOMINEES}
    info = {
        "source": source,
        "models": len(names),
        "nominees": list(NOMINEES),
        "sites": outcomes,
        "repeatable_advantage_in_enrolled_acquisitions": decision,
    }
    save(stage / "scores.json", json_bytes(info))
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("action", choices=("seal", "score"))
    c = cli.parse_args()
    out = seal(c.stage) if c.action == "seal" else score(c.stage)
    print(
        out["models"],
        out.get("repeatable_advantage_in_enrolled_acquisitions", "sealed"),
    )
