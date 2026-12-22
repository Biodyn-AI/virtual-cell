"""Combine two disjoint dose panels while choosing one strongest competitor per laboratory."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_drug_data import write_json
from repeat_drug_review import interval


def losses_by_family(loss, groups, roster):
    return np.stack([loss[:, groups == f].mean(1) for f in roster], axis=1)


def collect(panel, site):
    with (
        np.load(panel / "forecasts.npz") as forecasts,
        np.load(panel / "held.npz") as held,
    ):
        use = forecasts["sites"] == site
        assert np.array_equal(forecasts["families"], held["families"])
        assert np.array_equal(forecasts["drugs"], held["drugs"])
        return (
            forecasts["names"].tolist(),
            forecasts["families"][use],
            forecasts["drugs"][use],
            abs(forecasts["values"][:, use].astype(float) - held["actual"][use]),
        )


def combine(root, registry):
    records = {}
    md = pd.read_csv(registry, dtype=str)
    label = (
        md.dropna(subset=["gdsc_inchikey", "gdsc_name"])
        .drop_duplicates("gdsc_inchikey")
        .set_index("gdsc_inchikey")
        .gdsc_name.to_dict()
    )
    for site in ("CTRPv2", "GDSC2"):
        parts = [
            collect(root / d, site) for d in ("dose_replication", "dose_expansion")
        ]
        names = parts[0][0]
        active = names.index("robust_stack")
        others = np.delete(np.arange(len(names)), active)
        if (
            names != parts[1][0]
            or set(parts[0][1]) & set(parts[1][1])
            or set(parts[0][2]) & set(parts[1][2])
        ):
            raise ValueError(
                "Strata must share methods and differ in patients and drugs"
            )
        rng = np.random.default_rng(128761)
        pt = 0
        family_boot = np.zeros((len(names), 12000))
        double = np.zeros((len(names), 4000))
        tw_den = np.zeros(4000)
        by_drug = {}
        pooled = np.zeros(len(names))
        for _, families, drugs, loss in parts:
            fam = np.unique(families)
            chem, ipos = np.unique(drugs, return_inverse=True)
            count = len(fam)
            pt += count
            du = losses_by_family(loss, families, fam)
            pooled += du.sum(1)
            w = rng.multinomial(count, np.ones(count) / count, size=12000)
            family_boot += du @ w.T
            wc = rng.multinomial(len(chem), np.ones(len(chem)) / len(chem), size=4000)
            for i, f in enumerate(fam):
                in_family = families == f
                ww = wc[:, ipos[in_family]]
                den = ww.sum(1)
                double += ((loss[:, in_family] @ ww.T) / np.maximum(den, 1)) * w[
                    :4000, i
                ]
                tw_den += w[:4000, i] * (den > 0)
            for k in chem:
                hit = drugs == k
                fu = np.unique(families[hit])
                sing = losses_by_family(loss[:, hit], families[hit], fu)
                # Reuse the same family draws across compounds within each prespecified panel.
                j = np.searchsorted(fam, fu)
                sw = w[:, j]
                upto = sw.sum(1) > 0
                by_drug[k] = (
                    sing.mean(1),
                    sing @ sw[upto].T / sw[upto].sum(1),
                    len(fu),
                )
        fam_bt = family_boot / pt
        both_bt = double / tw_den
        scores = pooled / pt
        best = others[scores[others].argmin()]
        peers = {}
        for i, k in enumerate(names):
            if i == active:
                continue
            peers[k] = {
                "mae": float(scores[i]),
                "gain": float(scores[i] - scores[active]),
                "family_ci": interval(fam_bt[i] - fam_bt[active]),
                "family_drug_ci": interval(both_bt[i] - both_bt[active]),
            }
        chemical = {}
        for k, (mu, bts, n) in by_drug.items():
            bk = others[mu[others].argmin()]
            chemical[k] = {
                "name": label.get(k, k),
                "families": n,
                "candidate_mae": float(mu[active]),
                "pooled_rival": names[best],
                "gain_against_pooled_rival": float(mu[best] - mu[active]),
                "pooled_rival_family_ci": interval(bts[best] - bts[active]),
                "strongest_on_compound": names[bk],
                "gain_against_compound_best": float(mu[bk] - mu[active]),
                "reselected_family_ci": interval(bts[others].min(0) - bts[active]),
            }
        records[site] = {
            "families": pt,
            "chemicals": len(by_drug),
            "curves": sum(len(z[1]) for z in parts),
            "methods": len(names),
            "candidate": names[active],
            "candidate_mae": scores[active],
            "best": names[best],
            "gain": scores[best] - scores[active],
            "reselected_family_ci": interval(fam_bt[others].min(0) - fam_bt[active]),
            "reselected_family_drug_ci": interval(
                both_bt[others].min(0) - both_bt[active]
            ),
            "by_method": peers,
            "by_drug_exploratory_unadjusted": chemical,
        }
        print(
            site,
            records[site]["candidate_mae"],
            names[best],
            records[site]["gain"],
            records[site]["reselected_family_ci"],
            records[site]["reselected_family_drug_ci"],
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("registry", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write_json(
        a.output,
        {
            "designation": "Post-hoc stratified pooling. The expansion was requested after the nine-compound result. Model, endpoint and comparator bank unchanged.",
            "weighting": "Equal patient-family weight, with both resampling schemes stratified by panel. Chemical intervals are exploratory and unadjusted for comparisons.",
            "laboratories": combine(a.folder, a.registry),
        },
    )
