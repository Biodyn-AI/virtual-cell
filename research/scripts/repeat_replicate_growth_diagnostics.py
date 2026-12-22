"""Compare sealed forecasts with sharp declines and genuinely repeated physical measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_replicate_growth_sources import GROUP_KEYS, gate, sha
from repeat_sparse_count_declines import decline_summary


def growth(start, end):
    return np.log2((end + 1) / (start + 1))


def physical_reference(frame, forecasts, mode):
    """Match donors on the exact cell line, drug, dose and protocol at their own 48h scale."""
    keys = list(GROUP_KEYS)
    condition = ["site", "background", "line", "drug", "dose"]
    ids = ["acquisition", "plate"]
    if mode == "technical":
        condition += ids
        ids = ["well"]
    elif mode != "acquisition":
        raise ValueError(f"Unknown physical level {mode}")
    # Repeated positions are not new physical subjects. Within-acquisition wells get
    # equal weight when constructing an independent reference plate/dose mean.
    rows = (
        frame[frame.count72.notna()]
        .groupby(condition + ids, as_index=False)[["count48", "count72"]]
        .mean()
    )
    cases = []
    for _, repeated in rows.groupby(condition):
        if len(repeated) < 2:
            continue
        endpoint = growth(repeated.count48.to_numpy(), repeated.count72.to_numpy())
        for i, unit in enumerate(repeated.itertuples(index=False)):
            key = tuple(getattr(unit, k) for k in keys)
            peers = np.delete(endpoint, i)
            cases.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "nominee_mae": abs(endpoint[i] - forecasts[key]),
                    "other_consensus_mae": abs(endpoint[i] - peers.mean()),
                    "single_other_expected_mae": abs(endpoint[i] - peers).mean(),
                }
            )
    summary = {
        "all_positive_groups_within_cohort": len(frame[keys].drop_duplicates()),
        "matched_physical_units": len(cases),
        "assay_groups": 0,
    }
    if cases:
        # A group with more technical wells should not receive more statistical weight.
        groups = pd.DataFrame(cases).groupby(keys).mean()
        summary["assay_groups"] = len(groups)
        summary.update(groups.mean().to_dict())
    return summary


def analyze(stage, run):
    early = pd.read_csv(stage / "early_nuclear_counts.csv")
    seal = gate(stage, run, early.to_dict("records"))
    release = json.loads((stage / "f21_physical_release.json").read_text())
    path = stage / "late_nuclear_counts.csv"
    if release["late"] != sha(path) or release["joint_forecast_sha256"] != sha(
        run / "f21_joint_numeric_seal.json"
    ):
        raise ValueError("Physical measurement release has changed")
    physical = pd.read_csv(path)
    physical = physical[physical.dose > 0]
    with np.load(run / seal["forecast"], allow_pickle=False) as bank:
        ids = list(zip(*(bank[k].tolist() for k in GROUP_KEYS), strict=True))
        names = bank["names"].tolist()
        estimates = bank["values"]
    indices = dict(zip(ids, range(len(ids)), strict=True))
    primary = estimates[names.index(seal["nominee"])]
    forecasts = dict(zip(ids, primary, strict=True))
    references = {}
    strata = {}
    examples = []
    for cohort, frame in physical.groupby("cohort"):
        references[cohort] = {
            level: physical_reference(frame, forecasts, level)
            for level in ("acquisition", "technical")
        }
    panels = {
        **dict(tuple(physical.groupby("site"))),
        **dict(tuple(physical.groupby("cohort"))),
    }
    for label, frame in panels.items():
        means = frame.groupby(list(GROUP_KEYS))[
            ["count24", "count48", "count72"]
        ].mean()
        before = growth(means.count24.to_numpy(), means.count48.to_numpy())
        truth = growth(means.count48.to_numpy(), means.count72.to_numpy())
        chosen = [indices[k] for k in means.index]
        for group, mask in [
            ("all", np.isfinite(truth)),
            ("early_decreasing", before < 0),
            ("early_flat_or_increasing", before >= 0),
        ]:
            for fraction in (0.75, 0.5):
                strata[f"{label}/{group}/{fraction}"] = {
                    name: decline_summary(
                        truth[mask], estimates[m, chosen][mask], fraction
                    )
                    for m, name in enumerate(names)
                }
        if label in set(physical.site):
            for key, prev, obs, pred in zip(
                means.index, before, truth, primary[chosen], strict=True
            ):
                if min(obs, pred) <= np.log2(0.75):
                    examples.append(
                        {
                            **dict(zip(GROUP_KEYS, key, strict=True)),
                            "previous": prev,
                            "observed": obs,
                            "nominee": pred,
                        }
                    )
    return {
        "nominee": seal["nominee"],
        "joint_forecast_sha256": release["joint_forecast_sha256"],
        "physical_sha256": release["late"],
        "references": references,
        "declines": strata,
        "cases": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.stage, args.run), indent=2, allow_nan=False))
