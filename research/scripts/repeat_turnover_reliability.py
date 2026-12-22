"""Estimate local versus archived protein reliability without using any held local response."""

import argparse
import hashlib
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import ARCHIVE
from repeat_turnover_sparse_source import save_npz
from repeat_turnover_timed import ranks, summarize_genes
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = dict(ARCHIVE)
SOURCE.update(
    {
        s: ("2026-12-07-repeat-turnover-multichemistry", t)
        for s, t in (("padova", 7.5), ("colorado", 6), ("colorado_diff", 6))
    }
)
LAB = {"bcell": "heidelberg", "monocyte": "heidelberg", "colorado_diff": "colorado"}


def read(root, site, directory, hour):
    local = root / directory / (site + "_local.npz")
    truth = root / directory / (site + "_truth.npz")
    with np.load(local) as e, np.load(truth) as t:
        panel = summarize_genes(e, hour, t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            panel["late"] = np.nanmedian(panel["late_physical"], axis=1)
            raw = None
            if "peptides" in e:
                raw = e["peptides"]
            elif "old_peptides" in e and "new_peptides" in e:
                raw = np.minimum(e["old_peptides"], e["new_peptides"])
            panel["support"] = np.full(len(panel["gene"]), np.nan)
            if raw is not None:
                rows = np.array(
                    [
                        k.strip().upper() if k.strip() else "@" + str(v)
                        for k, v in zip(e["gene"], e["ids"], strict=True)
                    ]
                )
                support = np.nanmedian(
                    np.asarray(raw, float).reshape(len(rows), -1), axis=1
                )
                for i, g in enumerate(panel["gene"]):
                    panel["support"][i] = np.nanmedian(support[rows == g])
    panel["lab"] = LAB.get(site, site)
    panel["sources"] = {p.name: digest(p) for p in (local, truth)}
    return panel


def atlas_ranks(site, panels):
    receiving = panels[site]
    by_lab = defaultdict(list)
    for source in panels.values():
        if source["lab"] == receiving["lab"]:
            continue
        take = np.isfinite(source["late"]) & ~np.char.startswith(source["gene"], "@")
        if not take.any():
            continue
        quantile = dict(
            zip(source["gene"][take], ranks(source["late"][take]), strict=True)
        )
        by_lab[source["lab"]].append(
            [quantile.get(k, np.nan) for k in receiving["gene"]]
        )
    # Each physically independent laboratory has the same maximum contribution.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.column_stack(
            [np.nanmedian(by_lab[g], axis=0) for g in sorted(by_lab)]
        )


def optimum_weight(local, atlas, observed):
    delta = local - atlas
    take = abs(delta) > 1e-12
    if not take.any():
        return 0.5
    ratio = (observed[take] - atlas[take]) / delta[take]
    order = np.argsort(ratio, kind="stable")
    weights = abs(delta[take])[order]
    return float(
        np.clip(
            ratio[order][np.searchsorted(np.cumsum(weights), weights.sum() / 2)], 0, 1
        )
    )


def components(early, ranks_by_lab, y, training, query):
    q = np.nanmedian(early, axis=1)
    local = (
        IsotonicRegression(out_of_bounds="clip")
        .fit(q[training], y[training])
        .predict(q[query])
    )
    selected = ranks_by_lab[query]
    archive = np.quantile(y[training], np.nan_to_num(selected, nan=0.5))
    archive[np.isnan(selected)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prior = np.nanmedian(archive, axis=1)
        spread = np.nanmedian(abs(archive - prior[:, None]), axis=1)
    return (
        local,
        np.where(np.isfinite(prior), prior, local),
        np.nan_to_num(spread, nan=0.25),
    )


def forecast(panel, ranks_by_lab):
    genes = panel["gene"]
    early = panel["early"]
    train = panel["anchor"] & np.isfinite(panel["late"])
    query = ~panel["anchor"]
    y = np.where(train, panel["late"], np.nan)
    folds = np.array(
        [
            int.from_bytes(
                hashlib.sha256(("turnover reliability/" + g).encode()).digest()[:4],
                "big",
            )
            % 4
            for g in genes
        ]
    )
    estimates = np.full((len(genes), 3), np.nan)
    for fold in range(4):
        held = train & (folds == fold)
        if held.any():
            estimates[held] = np.column_stack(
                components(early, ranks_by_lab, y, train & ~held, held)
            )
    estimates[query] = np.column_stack(components(early, ranks_by_lab, y, train, query))
    local, atlas, spread = estimates.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanmedian(early, axis=1)
        n = np.isfinite(early).sum(1)
        mad = np.nanmedian(abs(early - q[:, None]), axis=1)
        se = np.nanstd(early, axis=1) / np.sqrt(n)
    support = panel["support"]
    reliability = np.c_[
        q,
        n,
        n / early.shape[1],
        mad,
        se,
        np.nan_to_num(np.log1p(support), nan=-1),
        np.isfinite(support),
        np.isfinite(ranks_by_lab).sum(1),
        spread,
        abs(local - atlas),
    ]
    inputs = np.c_[local, atlas, reliability]
    valid = train | query
    if not np.isfinite(inputs[valid]).all():
        raise ValueError("Nonfinite permitted reliability input")
    target = y[train]

    def ridge():
        return make_pipeline(StandardScaler(), Ridge(alpha=15.0))

    scale = []
    for predicted in (local, atlas):
        loss = np.log(0.01 + abs(predicted[train] - target))
        scale.append(ridge().fit(reliability[train], loss).predict(reliability[query]))
    delta = scale[1] - scale[0]

    def blend(weight):
        return atlas[query] + weight * (local[query] - atlas[query])

    bank = {
        "local/isotonic": local[query],
        "atlas/rank": atlas[query],
        "blend/equal": blend(0.5),
        "blend/global_mae": blend(optimum_weight(local[train], atlas[train], target)),
        "heteroscedastic/inverse_error": blend(expit(delta)),
        "variance_weighted": blend(expit(2 * delta)),
        "constant": np.full(query.sum(), np.median(target)),
    }
    methods = {
        "ridge": ridge(),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=6,
            max_features=0.8,
            n_jobs=1,
            random_state=437,
        ),
        "absolute_boost": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=100,
            max_leaf_nodes=12,
            min_samples_leaf=12,
            l2_regularization=1,
            random_state=437,
        ),
    }
    for k, model in methods.items():
        bank[k] = np.clip(model.fit(inputs[train], target).predict(inputs[query]), 0, 1)
    return bank


def archived_comparison(current, previous):
    gene_order = {g: i for i, g in enumerate(previous["ids"])}
    if (
        len(gene_order) != len(previous["ids"])
        or len(set(current["ids"])) != len(current["ids"])
        or set(current["ids"]) != set(gene_order)
    ):
        raise ValueError("Frozen archived benchmark has a different held gene roster")
    old = previous["values"][[gene_order[g] for g in current["ids"]]]
    y = current["observed"]
    keep = np.isfinite(y)
    old_loss = abs(old[keep] - y[keep, None]).mean(0)
    methods = current["names"].tolist()
    components = current["values"][keep][
        :, [methods.index("local/isotonic"), methods.index("atlas/rank")]
    ]
    low, high = components.min(1), components.max(1)
    oracle = np.clip(y[keep], low, high)
    return {
        "measured": int(keep.sum()),
        "archived_mae": dict(
            zip(previous["names"].tolist(), old_loss.tolist(), strict=True)
        ),
        "observations_outside_forecast_interval": float(
            np.mean((y[keep] < low) | (y[keep] > high))
        ),
        "best_possible_convex_mae_using_true_outcome": float(
            np.mean(abs(oracle - y[keep]))
        ),
    }


def compare_archives(root, output):
    report = {}
    for site in SOURCE:
        panels = output / (site + ".npz")
        if not panels.is_file():
            continue
        p = root / "2026-12-07-repeat-turnover-6to7h" / "forecasts" / (site + ".npz")
        if not p.is_file():
            p = (
                root
                / "2026-12-07-repeat-turnover-multichemistry"
                / "models"
                / (site + "_issued.npz")
            )
        with np.load(panels) as current, np.load(p) as previous:
            report[site] = archived_comparison(current, previous)
        report[site].update(
            archived_bank=str(p.relative_to(root)),
            archived_sha256=digest(p),
            fit_sha256=digest(panels),
        )
    immutable(output / "archived_comparisons.json", report)


def run(root, output):
    output.mkdir(exist_ok=True, parents=True)
    records = {s: read(root, s, d, t) for s, (d, t) in SOURCE.items()}
    report = {}
    for site, panel in records.items():
        train = panel["anchor"] & np.isfinite(panel["late"])
        query = ~panel["anchor"]
        seen = np.isfinite(panel["late"][query])
        out = {
            "lab": panel["lab"],
            "calibration": int(train.sum()),
            "issued": int(query.sum()),
            "measured": int(seen.sum()),
            "originals": panel["sources"],
        }
        report[site] = out
        if train.sum() < 30 or seen.sum() < 50:
            out["eligibility"] = "Too few measurable calibration or query genes"
            continue
        matched = atlas_ranks(site, records)
        bank = forecast(panel, matched)
        names = sorted(bank)
        values = np.column_stack([bank[n] for n in names])
        if not np.isfinite(values).all():
            raise ValueError("Incomplete forecast")
        target = panel["late"][query]
        errors = np.abs(values[seen] - target[seen, None]).mean(0)
        out.update(
            mae=dict(zip(names, errors.tolist(), strict=True)),
            external_atlas_coverage=int(np.isfinite(matched[query]).any(1).sum()),
        )
        save_npz(
            output / (site + ".npz"),
            dict(
                ids=panel["gene"][query],
                names=np.array(names),
                values=values,
                observed=target,
            ),
        )
        print(
            site,
            train.sum(),
            seen.sum(),
            names[np.argmin(errors)],
            out["mae"]["variance_weighted"],
            float(errors.min()),
            flush=True,
        )
    immutable(output / "development.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analyses", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.analyses, args.output)
    compare_archives(args.analyses, args.output)
