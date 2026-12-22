"""Verify frozen predictions before unlocking measured Sanger and Broad central doses."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_drug_data import digest, write_json
from repeat_drug_dose_review import seal as seal_base
from repeat_drug_review import interval


def seal(folder):
    sites = list(json.loads((folder / "cohort.json").read_text()))
    seal_base(folder)
    sealed = json.loads((folder / "seal.json").read_text())
    for name in (
        "frozen_code/repeat_drug_dose_robust.py",
        "frozen_code/repeat_drug_dose_replication_data.py",
        *[f"{s}_measured.csv.gz" for s in sites],
    ):
        sealed[name] = digest(folder / name)
    extra = folder / "frozen_code/repeat_drug_dose_new_labs.py"
    if extra.exists():
        sealed[str(extra.relative_to(folder))] = digest(extra)
    write_json(folder / "seal.json", sealed)


def score(folder):
    sites = list(json.loads((folder / "cohort.json").read_text()))
    for name, expected in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / name) != expected:
            raise ValueError(f"Sealed artifact changed: {name}")
    roster = pd.DataFrame(json.loads((folder / "truth_roster.json").read_text()))
    # Raw series were aggregated only within the same physical concentration.
    truth = []
    for site in sites:
        src = pd.read_csv(folder / f"{site}_measured.csv.gz").rename(
            columns={"dose": "center"}
        )
        q = roster[roster.site.eq(site)].merge(
            src, on=["family", "drug", "center"], validate="one_to_one", how="left"
        )
        if q.viability.isna().any():
            raise ValueError(f"Missing center at {site}")
        truth.append(q)
    truth = pd.concat(truth, ignore_index=True)
    with np.load(folder / "forecasts.npz") as predictions:
        for col, arr in [("family", "families"), ("drug", "drugs"), ("site", "sites")]:
            if not np.array_equal(truth[col], predictions[arr]):
                raise ValueError(f"Bad key alignment: {col}")
        names = predictions["names"].tolist()
        centers = predictions["values"].astype(float)
    active = names.index("robust_stack")
    others = np.delete(np.arange(len(names)), active)
    scores = {}
    for s in sites:
        idx = truth.site.eq(s)
        y = truth[idx].viability.to_numpy()
        families, group = np.unique(truth[idx].family, return_inverse=True)
        compounds, chem = np.unique(truth[idx].drug, return_inverse=True)
        loss = abs(centers[:, idx] - y)
        du = np.array([loss[:, group == i].mean(1) for i in range(len(families))]).T
        mae = du.mean(1)
        best = others[mae[others].argmin()]
        rng = np.random.default_rng(515327)
        pat = rng.multinomial(
            len(families), np.ones(len(families)) / len(families), size=12000
        )
        boot = du @ pat.T / len(families)
        mat = np.zeros((3000, len(names)))
        total = np.zeros(3000)
        weights = rng.multinomial(
            len(compounds), np.ones(len(compounds)) / len(compounds), size=3000
        )
        for i in range(len(families)):
            x = weights[:, chem[group == i]]
            den = x.sum(1)
            mat += pat[:3000, i, None] * (
                (x @ loss[:, group == i].T) / np.maximum(den, 1)[:, None]
            )
            total += pat[:3000, i] * (den > 0)
        two = (mat / total[:, None]).T
        generic = names.index("boosted_generic_stack")
        scores[s] = {
            "families": len(families),
            "drugs": len(compounds),
            "measured_curves": len(y),
            "methods": len(names),
            "candidate": names[active],
            "best": names[best],
            "mae": dict(zip(names, mae)),
            "gain": mae[best] - mae[active],
            "reselected_ci": interval(boot[others].min(0) - boot[active]),
            "fixed_best_ci": interval(boot[best] - boot[active]),
            "family_drug_reselected_ci": interval(two[others].min(0) - two[active]),
            "generic_stack_ci": interval(boot[generic] - boot[active]),
            "median_observed_viability": float(np.median(y)),
        }
    np.savez_compressed(
        folder / "held.npz",
        actual=truth.viability.to_numpy(),
        families=truth.family.to_numpy(str),
        sites=truth.site.to_numpy(str),
        drugs=truth.drug.to_numpy(str),
    )
    write_json(folder / "scores.json", scores)
    for s, d in scores.items():
        print(
            s,
            d["best"],
            {
                k: d["mae"][k]
                for k in (
                    d["candidate"],
                    d["best"],
                    "shaped_stack",
                    "boosted_generic_stack",
                )
            },
            d["reselected_ci"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (seal if args.stage == "seal" else score)(args.folder)
