"""Descriptive cross-study dose matching for the two released AML cohorts."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_sequential import crossed_gain


def matching_rows(drugs, doses, peer_drugs, peer_doses):
    matches = {k: np.zeros(len(drugs), dtype=bool) for k in ("compound", "center", "full_grid", "any_dose")}
    for drug in np.intersect1d(drugs, peer_drugs):
        rows = drugs == drug
        matches["compound"][rows] = True
        # Both datasets report micromolar. Compare the reported doses, not their ranks.
        peer = np.unique(peer_doses[peer_drugs == drug], axis=0)
        close = np.isclose(doses[rows, None, :], peer[None, :, :], rtol=1e-6, atol=1e-10)
        matches["center"][rows] = close[:, :, 2].any(axis=1)
        matches["full_grid"][rows] = close.all(axis=2).any(axis=1)
        any_close = np.isclose(doses[rows, :, None], np.unique(peer), rtol=1e-6, atol=1e-10)
        matches["any_dose"][rows] = any_close.any(axis=(1, 2))
    return matches


def load_sites(folder, prefix):
    path = folder / (prefix + "forecasts.npz")
    seal = json.loads((folder / (prefix + "forecast_seal.json")).read_text())
    if digest(path) != seal["forecasts"]:
        raise ValueError("Numeric freeze changed")
    with np.load(path) as bank, np.load(folder / "truth.npz") as truth, np.load(folder / "native.npz") as native:
        q = ~native["training"]
        if not (np.array_equal(bank["registry_index"], native["registry_index"][q])
                and np.array_equal(bank["registry_index"], truth["registry_index"])):
            raise ValueError("Observation order disagrees")
        names = bank["names"].tolist()
        values = bank["values"][[names.index(k) for k in ("tabicl_hill_median", "tabicl_direct_median")]]
        doses = 10 ** native["concentrations_log10"][q]
        sites = {}
        for site in np.unique(bank["site"]):
            select = (bank["site"] == site) & np.isfinite(truth["actual"])
            sites[site] = (bank["family"][select], bank["drug"][select], doses[select], values[:, select], truth["actual"][select])
        return sites


def compare(left, right):
    family, drug, dose, values, truth = left
    matches = matching_rows(drug, dose, right[1], right[2])
    report = {}
    for kind, keep in matches.items():
        drugs = sorted(set(drug[keep]))
        entry = {"molecules": drugs, "rows": int(keep.sum()), "patients": int(len(set(family[keep])))}
        if drugs and kind in ("center", "full_grid"):
            args = (values[:, keep], truth[keep], family[keep], drug[keep], 0)
            lo = crossed_gain(*args, 0.025)
            entry["direct_mae_minus_hill_mae"] = lo["gain"]
            if len(drugs) > 1:
                entry["crossed_CI95"] = [lo["lower_one_sided"], crossed_gain(*args, 0.975)["lower_one_sided"]]
        report[kind] = entry
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("followup", type=Path)
    opts = p.parse_args()
    sites = load_sites(opts.original, "") | load_sites(opts.followup, "followup_")
    pairs = {}
    for a, b in itertools.combinations(sorted(sites), 2):
        pairs[f"{a} versus {b}"] = {a: compare(sites[a], sites[b]), b: compare(sites[b], sites[a])}
    write_json(opts.followup / "matched_doses.json", {"postrelease": True, "rtol": 1e-6, "atol_micromolar": 1e-10, "pairs": pairs})
