"""Test a fixed MYC fragment observer after allowing separate vehicle scaling at each clock."""
from itertools import combinations
from math import log2
from pathlib import Path
from statistics import mean

from review_myc_fragment_feasibility import coefficient_interval, minimum_slack
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def paired_constraints(stocks, observations):
    rows = []
    for first, second in combinations(observations, 2):
        a, b = observations[first], observations[second]
        require(a.keys() == b.keys() and a, "Unmatched Gross culture collections")
        # The same physical PBS sample occurs in both folds and cancels within collection.
        ratios = [a[rep]/b[rep] for rep in a]
        rows.append((*stocks[first], *stocks[second], min(ratios), max(ratios)))
    return rows


def calibrate_on_two(stocks, ratios, donors, held, ceiling):
    first, second = donors
    u, i = stocks[first]
    v, j = stocks[second]
    det = u*j - v*i
    if abs(det) < 1e-12:
        return dict(predicted=None, reason="Collinear training profiles")
    # A common multiplicative shift is absorbed by a and b. The two donor
    # observations solve for both coefficients and leave the third ligand untouched.
    a = (ratios[first]*j-ratios[second]*i)/det
    b = (u*ratios[second]-v*ratios[first])/det
    if a <= 0 or -b/a >= ceiling:
        return dict(predicted=None, reason="No finite positive fragment sensitivity", upper_weight=a, distal_weight=b)
    u_held, i_held = stocks[held]
    return dict(predicted=a*u_held+b*i_held, coefficient=-b/a, upper_weight=a, distal_weight=b)


def assess():
    paths = [RESULTS/name for name in ("myc_fragment_collection_feasibility.json.gz",
             "myc_fragment_held_ligands.json.gz", "myc_two_clock_fragment_observer.json.gz")]
    ranges, held, egf = map(read_json, paths)
    results = {}
    for name, profile in held["profiles"].items():
        ceiling = profile["observer"]["max_baseline_intact_fraction"]
        clocks, all_rows = {}, []
        for hour in ("1", "24"):
            base = "p" + hour
            u0 = egf["upper"][base]
            i0 = egf["profiles"][name]["distal"][base]
            stocks = {"EGF": (egf["upper"]["e"+hour], egf["profiles"][name]["distal"]["e"+hour])}
            for ligand in ("OSM", "EGF_TGFB"):
                row = profile["held_measurements"][ligand+hour]
                stocks[ligand] = (row["upstream"]*u0, row["distal"]*i0)
            paired = {name: ranges["observed"][name+hour]["paired"] for name in stocks}
            rows = paired_constraints(stocks, paired)
            all_rows.extend(rows)
            summaries = {ligand: ranges["observed"][ligand+hour]["arm_medians"] for ligand in stocks}
            holdouts = {}
            for target in stocks:
                donors = [ligand for ligand in stocks if ligand != target]
                fit = calibrate_on_two(stocks, summaries, donors, target, ceiling)
                fit.update(observed=summaries[target], donors=donors)
                if fit["predicted"] is not None:
                    fit["absolute_error_log2"] = abs(log2(fit["predicted"]/summaries[target]))
                holdouts[target] = fit
            clocks[hour] = dict(paired_coefficient_interval=coefficient_interval(rows, ceiling),
                                required_extra_log2=minimum_slack(rows, ceiling), holdouts=holdouts)
        valid = [r["absolute_error_log2"] for clock in clocks.values() for r in clock["holdouts"].values()
                 if r["predicted"] is not None]
        results[name] = dict(clocks=clocks, valid_holdouts=len(valid), mean_error_valid_only=mean(valid) if valid else None,
                             shared_interval=coefficient_interval(all_rows, ceiling),
                             all_required_extra_log2=minimum_slack(all_rows, ceiling))
    return dict(profiles=results, source_sha256={p.name:sha(p) for p in paths}, reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    save(RESULTS/"myc_fragment_treated_contrasts.json.gz", assess())
