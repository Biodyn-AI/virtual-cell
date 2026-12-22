"""Patient and patient-by-protein bootstrap intervals for every retained primary forecast."""

import argparse
import json
from pathlib import Path
import numpy as np


def bootstrap(folder, lane, sites, active):
    predpath = folder / (
        "eligible_forecasts.npz" if lane == "atlas" else "forecasts.npz"
    )
    forecasts = dict(np.load(predpath))
    if lane == "partners":
        forecasts.update(dict(np.load(folder / "mofa.npz")))
    methods = sorted({n.split("__", 1)[1] for n in forecasts})
    cache = {}
    out = {}
    for s, site in enumerate(sites):
        q = np.load(folder / (site + ".npz"))
        h = np.load(folder / (site + "_held.npz"))
        truth = h["truth"]
        if lane == "partners":
            target = q["links"].any(0)
            mask = np.isfinite(truth) & (np.isfinite(q["y"]).sum(0) >= 6)
            sd = h["scale"]
        elif lane == "atlas":
            target = np.ones(truth.shape[1], bool)
            mask = np.isfinite(truth) & h["valid"][None] & h["available"]
            sd = h["sd"]
        else:
            target = np.ones(truth.shape[1], bool)
            mask = h["mask"]
            sd = h["sd"]
        obs = mask[:, target]
        valid = obs.any(1)
        obs = obs[valid]
        est = np.stack([forecasts[site + "__" + n][:, target][valid] for n in methods])
        y = truth[:, target][valid]
        errors = np.where(obs[None], abs(est - y) / sd[target], 0)
        n, g = obs.shape
        rng = np.random.default_rng(6252 + s)
        bydonor = errors.sum(2) / obs.sum(1)
        draws = rng.integers(n, size=(4000, n))
        donor = bydonor[:, draws].mean(2)
        # Shared accession draws retain the dependence between laboratories'
        # panels when the two same-lab panels are pooled below.
        nrep = 1000
        gene_counts = (
            np.random.default_rng(31136)
            .multinomial(g, np.repeat(1 / g, g), size=nrep)
            .T.astype("f4")
        )
        denominator = obs.astype("f4") @ gene_counts
        sample = rng.integers(n, size=(nrep, n))
        rep = np.arange(nrep)[:, None]
        included = denominator[sample, rep] > 0
        two = []
        for err in errors:
            err = err.astype("f4") @ gene_counts
            val = (err / np.maximum(denominator, 1))[sample, rep]
            two.append(np.sum(val * included, 1) / np.maximum(included.sum(1), 1))
        cache[site] = (bydonor.mean(1), donor, np.asarray(two))
    if {"NCI60", "CRC65"}.issubset(sites):
        cache["Frejno_equal_panels"] = tuple(
            (a + b) / 2 for a, b in zip(cache["NCI60"], cache["CRC65"])
        )
    ci = lambda v: np.quantile(v, [0.025, 0.975]).tolist()
    for site, (point, donor, two) in cache.items():
        nominated = methods.index(active)
        others = np.flatnonzero(np.arange(len(methods)) != nominated)
        banks = {}
        for i, k in enumerate(methods):
            banks[k] = dict(
                mae=float(point[i]),
                donor_ci=ci(donor[i]),
                donor_protein_ci=ci(two[i]),
                gain_vs_candidate=float(point[i] - point[nominated]),
                paired_donor_ci=ci(donor[i] - donor[nominated]),
                paired_donor_protein_ci=ci(two[i] - two[nominated]),
            )
        out[site] = dict(
            candidate=active,
            methods=banks,
            competitor_reselection_donor_ci=ci(donor[others].min(0) - donor[nominated]),
            competitor_reselection_donor_protein_ci=ci(
                two[others].min(0) - two[nominated]
            ),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    old = ("Shi", "NCI60", "CRC65")
    new = ("Lawrence", "Guo")
    lanes = (
        ("partners", ".", old, "assembly_ensemble"),
        ("atlas", "atlas", old, "reliability_ensemble"),
        ("new_labs", "new_labs", new, "reliability_strata_12"),
        ("robust", "robust", new, "conditional_median_mixture"),
    )
    out = {
        name: bootstrap(folder / sub, name, sites, active)
        for name, sub, sites, active in lanes
    }
    (folder / "method_intervals.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
