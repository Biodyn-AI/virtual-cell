"""Score the frozen external RNA forecasts with paired genes and physical replicates."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from repeat_bulk_rna_observations import fractions, leave_one_replicate_out
from repeat_bulk_rna_release import NOMINEE, REGISTRATION
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest

ALPHA = .05 / (65 * 66)
SEED = 6501
DRAWS = 131072


def paired_bootstrap(losses, names, nominee, draws, seed, workspace, alpha=ALPHA):
    """Use identical gene multiplicities at both labs when the rows are common genes."""
    n, size = losses[0].shape
    if n < 1 or any(v.shape != (n, size) or not np.isfinite(v).all() for v in losses):
        raise ValueError("Unmatched laboratory or incomplete absolute errors")
    others = np.arange(size) != nominee
    rng = np.random.default_rng(seed)
    reports, minimum = [], []
    with tempfile.TemporaryDirectory(dir=workspace) as temp:
        # Store method distributions on the external volume. Only one weight batch and
        # a small block of method columns are materialized during quantile extraction.
        banks = [np.lib.format.open_memmap(Path(temp) / f"study_{i}.npy", mode="w+",
                 dtype="float64", shape=(draws, size)) for i in range(len(losses))]
        for start in range(0, draws, 64):
            end = min(start + 64, draws)
            w = rng.multinomial(n, np.full(n, 1/n), size=end-start).astype(float)
            for bank, loss in zip(banks, losses, strict=True):
                bank[start:end] = (w @ loss) / n
        for bank, loss in zip(banks, losses, strict=True):
            point = loss.mean(axis=0)
            reference = np.array(bank[:, nominee])
            closest, distinct_closest = np.full(draws, np.inf), np.full(draws, np.inf)
            methods = {}
            distinct = np.any(loss != loss[:, [nominee]], axis=0)
            for start in range(0, size, 12):
                end = min(size, start + 12)
                sample = np.array(bank[:, start:end])
                gain = sample - reference[:, None]
                q_error, q_gain = (np.quantile(v, [.025, .975], axis=0) for v in (sample, gain))
                for i, name in enumerate(names[start:end]):
                    methods[name] = {"mae": float(point[start+i]), "mae_95": q_error[:, i].tolist(),
                                     "paired_gain_95": q_gain[:, i].tolist()}
                for mask, minima in ((others, closest), (distinct, distinct_closest)):
                    keep = mask[start:end]
                    if keep.any():
                        np.minimum(minima, gain[:, keep].min(axis=1), out=minima)
            gap = point[others].min() - point[nominee]
            # Each independent gene contributes a loss difference in [-1, 1].
            penalty = np.sqrt(2*np.log(others.sum()/alpha)/n)
            reports.append({"n": n, "methods": methods, "draws": draws, "seed": seed,
                            "all_rivals_point_gain": float(gap), "rank": 1+int((point < point[nominee]).sum()),
                            "reselected_all_95": np.quantile(closest, [.025, .975]).tolist(),
                            "reselected_distinct_95": np.quantile(distinct_closest, [.025, .975]).tolist()
                            if distinct.any() else None,
                            "family_empirical_lower": float(np.quantile(closest, alpha)),
                            "family_simultaneous_hoeffding_lower": max(-1., float(gap-penalty)),
                            "family_alpha": alpha})
            minimum.append(closest)
        # A draw supports a positive advantage at both sites only if its smaller gain is positive.
        both = np.min(minimum, axis=0)
        joint = {"genes": n, "advantage_at_both_sites_95": np.quantile(both,[.025,.975]).tolist(),
                 "family_empirical_lower": float(np.quantile(both, alpha)),
                 "fraction_draws_positive_at_all_sites": float(np.mean(both > 0))}
    return reports, joint


def point_scores(y, predictions, names, mask):
    take = mask & np.isfinite(y)
    if not take.any():
        return {"genes": 0, "mae": {}}
    losses = np.abs(predictions[take] - y[take, None]).mean(axis=0)
    return {"genes": int(take.sum()), "mae": dict(zip(names, losses.tolist(), strict=True))}


def score(root, *, registration=REGISTRATION, nominee=NOMINEE, seed=SEED, alpha=ALPHA):
    seal_file = root / "forecast_seal.json"
    seal = json.loads(seal_file.read_text())
    if seal["registration"] != registration or seal["nominee"] != nominee or digest(root/"all_forecasts.npz") != seal["forecasts"]:
        raise ValueError("Forecast identity changed")
    with np.load(root/"all_forecasts.npz") as bank:
        ids, names, values = bank["ids"], bank["names"].tolist(), bank["values"]
    ni = names.index(nominee)
    with np.load(root/"inputs/query.npz") as query:
        take = query["primary"] if "primary" in query else np.ones(len(query["ids"]), dtype=bool)
        if not np.array_equal(query["ids"][take],ids) or digest(root/"inputs/query.npz") != seal["inputs_and_banks"]["inputs/query.npz"]:
            raise ValueError("Wrong scoring covariates")
        site_col, depth, coverage = (query[k][take] for k in ("site", "depth", "coverage"))
    sites, observations = {}, {}
    for site in ("Melbourne", "SanDiego"):
        src = root/"held"/(site+".npz")
        record = json.loads(src.with_suffix(".json").read_text())
        if digest(src) != record["held"] or record["seal"] != digest(seal_file):
            raise ValueError("Held observations detached from enrolled forecasts")
        with np.load(src) as z:
            genes, counts = z["genes"], z["counts"]
        mask = site_col == site
        if ids[mask].tolist() != [site+"/"+g for g in genes]:
            raise ValueError("Held gene order differs")
        y, pred = fractions(counts), values[mask]
        obs = np.isfinite(y)
        observations[site] = (genes, y, pred)
        loss = np.abs(pred[obs] - y[obs,None])
        (primary,), _ = paired_bootstrap([loss], names, ni, DRAWS, seed, root, alpha)
        ties = {}
        for j, name in enumerate(names):
            key = hashlib.sha256(pred[:,j].astype("<f8").tobytes()).hexdigest()
            ties.setdefault(key, []).append(name)
        primary["identical_forecast_groups"] = [v for v in ties.values() if len(v)>1]
        lower, refs = depth[mask], coverage[mask]
        strata = {"early_depth_20_to_99": lower < 100, "early_depth_100_to_999": (lower >= 100)&(lower < 1000),
                  "early_depth_1000_or_more": lower >= 1000, **{f"historical_labs_{i}": refs==i for i in range(3)}}
        replicates = []
        for j in range(counts.shape[1]):
            single, remaining = leave_one_replicate_out(counts, j)
            both = np.isfinite(single) & np.isfinite(remaining)
            replicates.append({"replicate": j+1, "measured_genes": int(both.sum()),
                               "additional_measurement_mae":float(np.abs(remaining[both]-single[both]).mean()),
                               "forecasts_vs_single":point_scores(single,pred,names,np.isfinite(single)),
                               "forecasts_vs_remaining_matched":point_scores(remaining,pred,names,both)})
        sites[site] = {"enrolled":len(y), "unmeasured":int((~obs).sum()), "primary":primary,
                       "strata":{k:point_scores(y,pred,names,v) for k,v in strata.items()},
                       "physical_replicates":replicates,"measurement":record}
    first, second = observations.values()
    if not np.array_equal(first[0], second[0]):
        raise ValueError("Common-gene bootstrap requires identical ordering")
    common = np.isfinite(first[1]) & np.isfinite(second[1])
    losses = [np.abs(pred[common]-y[common,None]) for _,y,pred in (first,second)]
    common_sites, joint = paired_bootstrap(losses,names,ni,DRAWS,seed,root,alpha)
    immutable(root/"held_results.json", {"seal":digest(seal_file),"nominee":nominee,"methods":len(names),
              "sites":sites,"common_sites":dict(zip(sites,common_sites,strict=True)), "joint":joint})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    score(cli.parse_args().root)
