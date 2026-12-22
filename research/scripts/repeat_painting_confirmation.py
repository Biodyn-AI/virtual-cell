"""Allocate mutually disjoint compounds and new physical production batches without outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pandas as pd
from repeat_painting_data import VEHICLE
from repeat_painting_fetch import fetch


def select(folder):
    root = folder.parent
    cohorts = {
        "confirmation_a": ((2,), (6, 10)),
        "confirmation_b": ((9,), (5, 11)),
        "confirmation_c": ((3,), (8, 1)),
        "confirmation_d": ((8,), (2, 3)),
    }
    donors, receivers = cohorts[folder.name]
    primary = folder.name == "confirmation_a"
    followup = folder.name in ("confirmation_c", "confirmation_d")
    sites = (*donors, *receivers)
    metadata = root / "source"
    p = pd.read_csv(metadata / "plate.csv.gz", dtype=str)
    w = pd.read_csv(metadata / "well.csv.gz", dtype=str).merge(
        p, validate="many_to_one"
    )
    excludes = set(w[w.Metadata_PlateType == "TARGET2"].Metadata_JCP2022.dropna()) | {
        VEHICLE
    }
    prior = set()
    previous_plates = set()
    prior_cases = ["production", "nuclear"]
    if followup:
        prior_cases += ["confirmation_a", "confirmation_b"]
    if folder.name == "confirmation_d":
        prior_cases.append("confirmation_c")
    for case in prior_cases:
        spec = json.loads((root / case / "registry.json").read_text())
        excludes.update(spec["compounds"])
        for r in spec["plates"]:
            site = r["Metadata_Source"]
            previous_plates.add((site, r["Metadata_Plate"]))
            previous_receivers = spec.get(
                "receivers", (6, 10) if case == "production" else (5, 11)
            )
            exclude_batch = (
                int(site.split("_")[1]) in previous_receivers
                if folder.name == "confirmation_d"
                else not followup or site != f"source_{donors[0]}"
            )
            if exclude_batch:
                prior.add((site, r["Metadata_Batch"]))
    if not primary and not followup:
        excludes.update(
            json.loads((root / "confirmation_a" / "registry.json").read_text())[
                "compounds"
            ]
        )
    rows = w[(w.Metadata_PlateType == "COMPOUND") & ~w.Metadata_JCP2022.isin(excludes)]
    rows = rows[
        ~rows.set_index(["Metadata_Source", "Metadata_Batch"]).index.isin(prior)
    ]
    rows = rows[
        ~rows.set_index(["Metadata_Source", "Metadata_Plate"]).index.isin(
            previous_plates
        )
    ]
    rosters = {}
    batch = {}
    for s in sites:
        sub = rows[rows.Metadata_Source == f"source_{s}"]
        rosters[s] = {
            k: set(g.Metadata_JCP2022.dropna())
            for k, g in sub.groupby("Metadata_Plate")
        }
        batch[s] = (
            sub.drop_duplicates("Metadata_Plate")
            .set_index("Metadata_Plate")
            .Metadata_Batch.to_dict()
        )
    common = set.intersection(*(set.union(*rosters[s].values()) for s in sites))
    final = receivers[-1]
    plates = {s: [] for s in sites}
    count = Counter()
    unselected = common.copy()
    for _ in range(36):
        options = [k for k in rosters[final] if rosters[final][k] & unselected]
        if not options:
            break
        k = min(
            options,
            key=lambda k: (
                count[batch[final][k]],
                -len(rosters[final][k] & unselected),
                k,
            ),
        )
        plates[final].append(k)
        count[batch[final][k]] += 1
        unselected -= rosters[final][k]
    cohort = common - unselected
    for s in sites[:-1]:
        count = Counter()
        remain = cohort.copy()
        for _ in range(52):
            k = min(
                rosters[s],
                key=lambda k: (-len(rosters[s][k] & remain), count[batch[s][k]], k),
            )
            if not (rosters[s][k] & remain):
                break
            plates[s].append(k)
            count[batch[s][k]] += 1
            remain -= rosters[s][k]
    ids = sorted(
        set.intersection(
            cohort, *(set.union(*(rosters[s][k] for k in plates[s])) for s in sites)
        )
    )
    records = []
    for s in sites:
        records += p[
            (p.Metadata_Source == f"source_{s}") & p.Metadata_Plate.isin(plates[s])
        ].to_dict("records")
    if set(ids) & excludes or any(
        (r["Metadata_Source"], r["Metadata_Batch"]) in prior for r in records
    ):
        raise ValueError("Prior sample reused")
    spec = dict(
        donors=donors,
        receivers=receivers,
        compounds=ids,
        plates=records,
        joint_eligible=len(common),
    )
    (folder / "registry.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(
        folder.name,
        len(ids),
        [(s, len(plates[s]), len({batch[s][k] for k in plates[s]})) for s in sites],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "acquire"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.stage == "select":
        select(a.folder)
    else:
        s = json.loads((a.folder / "registry.json").read_text())
        source = a.folder / "source"
        source.mkdir(exist_ok=True)
        fetch(
            source,
            (*s["donors"], *s["receivers"]),
            plates=s["plates"],
            manifest="production_profiles.json",
        )
