"""Verify equal receiving budgets and historical identity coverage before sealing generic forecasts."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_painting_history_generic import check_separation, site_arrays


def seal(root, cohort, sites, verified=False):
    family = root / cohort
    out = (family / "verified" if verified else family) / "generic"
    repo = Path(__file__).resolve().parents[1]
    archive = (
        root
        / "historical_transfer"
        / ("history_verified.npz" if verified else "history.npz")
    )
    lookup = root / "euopenscreen/jump_chemical_parents.csv.gz"
    contents = {}
    summary = {}
    with np.load(family / "inputs.npz") as inputs, np.load(archive) as history:
        catalog = pd.read_csv(lookup, dtype=str).set_index("id", verify_integrity=True)
        unique = np.unique(history["id"])
        rows = catalog.loc[unique]
        check_separation(inputs["ids"], rows.parent.dropna())
        # A structure parser could not produce a normalized parent for these accessions.
        # Also compare the independently published InChIKey and report its weaker identity evidence.
        unresolved = rows[rows.parent.isna()]
        if verified and len(unresolved):
            raise ValueError(
                "An unresolved historical identity entered the verified cohort"
            )
        check_separation(inputs["ids"], unresolved.published.dropna())
        summary["historical_identity"] = {
            "profiles": len(history["id"]),
            "distinct_accessions": len(rows),
            "resolved_parents": int(rows.parent.notna().sum()),
            "unresolved": unresolved.published.fillna("").to_dict(),
            "unresolved_profiles": int(np.isin(history["id"], unresolved.index).sum()),
            "verified_connectivity_overlap": 0,
            "publisher_key_overlap_in_unresolved": 0,
        }
        for site in sites:
            if verified:
                for key, path in {
                    "inputs": family / "inputs.npz",
                    "history": archive,
                    "forecast": out / ("site" + site + ".npz"),
                }.items():
                    if (
                        hashlib.sha256(path.read_bytes()).hexdigest()
                        != json.loads((out / ("site" + site + ".json")).read_text())[
                            key
                        ]
                    ):
                        raise ValueError(
                            "Issued receipt differs from sealed inputs or predictions"
                        )
            _, _, _, cal, held = site_arrays(inputs, site)
            # The external panels have only structure-verified forecasts. Earlier
            # receiving panels also retained the preliminary all-accessions bank.
            baseline_path = (family / "verified" if verified else family) / (
                "statistical_" + site + ".npz"
            )
            if not baseline_path.exists():
                baseline_path = family / ("statistical_" + site + ".npz")
            with (
                np.load(out / ("site" + site + ".npz")) as bank,
                np.load(baseline_path) as baseline,
            ):
                for role, indices in [("ids", held), ("anchors", cal)]:
                    ids = inputs["ids"][indices]
                    np.testing.assert_array_equal(bank[role + site], ids)
                    np.testing.assert_array_equal(
                        np.sort(ids), np.sort(baseline[role + site])
                    )
                if not np.isfinite(bank["values" + site]).all():
                    raise ValueError("Nonfinite forecast")
                contents.update({k: bank[k] for k in bank})
                summary[site] = {
                    "calibrators": len(cal),
                    "queries": len(held),
                    "methods": len(bank["labels" + site]),
                }
    aggregate = out / "forecasts.npz"
    if aggregate.exists():
        with np.load(aggregate) as existing:
            if set(existing.files) != set(contents) or any(
                not np.array_equal(existing[k], v) for k, v in contents.items()
            ):
                raise ValueError("Existing forecast differs")
    else:
        np.savez_compressed(aggregate, **contents)
    for path in [
        repo / "docs/repeat_painting_history_generic_plan.md",
        *[
            repo / "scripts" / (f + ".py")
            for f in (
                "repeat_painting_history_generic",
                "repeat_painting_eu_replicates",
                "repeat_painting_history_generic_remote",
                "repeat_painting_history_generic_seal",
            )
        ],
    ]:
        shutil.copyfile(path, out / path.name)
    (out / "eligibility.json").write_text(json.dumps(summary, indent=2) + "\n")
    paths = [
        aggregate,
        family / "inputs.npz",
        archive,
        lookup,
        out / "eligibility.json",
        *sorted(out.glob("*.py")),
        *sorted(out.glob("*.md")),
        *sorted(out.glob("site*.npz")),
    ]
    with (out / "forecast.sha256").open("w") as log:
        for p in paths:
            with p.open("rb") as file:
                print(
                    hashlib.file_digest(file, "sha256").hexdigest(),
                    os.path.relpath(p, out),
                    sep="  ",
                    file=log,
                )
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("painting", type=Path)
    cli.add_argument("cohort")
    cli.add_argument("sites", nargs="+")
    cli.add_argument("--verified", action="store_true")
    args = cli.parse_args()
    seal(args.painting, args.cohort, args.sites, args.verified)
