"""Compare the fixed AML forecast with an independent technical replicate at the same dose."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_drug_aml_registry import resolve_specimens
from repeat_drug_data import digest, write_json
from repeat_drug_sequential import crossed_gain
from repeat_drug_tabicl_score import assess


def repeated_reference(replicates, values):
    # A duplicated replicate number still contributes just one physical repeat.
    reps = {}
    for number, value in zip(replicates, values):
        if pd.notna(value):
            v = float(value)
            if np.isfinite(v):
                reps.setdefault(int(number), []).append(v / 100)
    order = sorted(reps)
    if len(order) < 2:
        return None
    return float(np.median(reps[order[0]])), float(
        np.median([np.median(reps[k]) for k in order[1:]])
    )


def evaluate(folder):
    freeze = json.loads((folder / "forecast_seal.json").read_text())
    if freeze["forecasts"] != digest(folder / "forecasts.npz"):
        raise ValueError("Frozen cohort changed")
    with np.load(folder / "forecasts.npz") as bank:
        query = bank["site"] == "OHSU"
        pred = bank["values"][:, query]
        families = bank["family"][query]
        drugs = bank["drug"][query]
        names = bank["names"].tolist()
        ids = bank["registry_index"][query]
    with gzip.open(folder / "curve_registry.jsonl.gz", "rt") as s:
        roster = [json.loads(line) for line in s]
    people = pd.DataFrame([roster[i] for i in ids])
    people["rounded_center"] = [round(np.log10(g[2]), 7) for g in people.five_doses_uM]
    people["query_index"] = np.arange(len(ids))
    source = folder / "source"
    barcodes = ["dbgap_subject_id", "dbgap_dnaseq_sample", "dbgap_rnaseq_sample"]
    group = [
        "specimen",
        "run_index",
        "inhibitor_panel",
        "plate_num",
        "source_drug",
        "rounded_center",
    ]
    raw = pd.read_csv(
        next(source.glob("*raw_inhibitor*.txt")),
        sep="\t",
        usecols=barcodes
        + [
            "run_index",
            "inhibitor_panel",
            "plate_num",
            "well_concentration",
            "replicate",
            "inhibitor",
            "normalized_viability",
        ],
        dtype={col: "string" for col in [*barcodes, "normalized_viability"]},
    )
    identity = raw[barcodes].drop_duplicates()
    mapping = pd.read_excel(next(source.glob("*sample_mapping.xlsx")), dtype="string")
    raw = raw.merge(
        resolve_specimens(identity, mapping), on=barcodes, validate="many_to_one"
    )
    raw["rounded_center"] = np.log10(raw.well_concentration).round(7)
    selected = raw.rename(columns={"inhibitor": "source_drug"}).merge(
        people[group + ["query_index"]], on=group, validate="many_to_one"
    )
    take = []
    repeat = []
    target = []
    for i, series in selected.groupby("query_index"):
        if series.replicate.nunique() >= 2:
            pair = repeated_reference(series.replicate, series.normalized_viability)
            if pair is not None:
                take.append(i)
                repeat.append(pair[0])
                target.append(pair[1])
    indices = np.asarray(take, int)
    q = pred[:, indices]
    y = np.asarray(target)
    candidate = json.loads((folder / "selected_procedure.json").read_text())["selected"]
    chosen = names.index(candidate)
    info = assess(
        [*names, "first_technical_replicate"],
        np.r_[q, np.asarray(repeat)[None, :]],
        y,
        families[indices],
        drugs[indices],
        candidate=candidate,
        original_names=names[:48],
    )
    comparison = crossed_gain(
        np.stack([q[chosen], repeat]), y, families[indices], drugs[indices], 0, 0.0125
    )
    pair_matrix = np.stack([q[chosen], repeat])
    upper = crossed_gain(pair_matrix, y, families[indices], drugs[indices], 0, 0.9875)
    comparison["CI_97.5pct"] = [comparison["lower_one_sided"], upper["lower_one_sided"]]
    # The registered first-repeat forecast uses the remaining repeats as the common target.
    # Reversing the direction checks whether the result depends on that ordering.
    reversed_pair = np.stack([q[chosen], y])
    first = np.asarray(repeat)
    reverse = crossed_gain(
        reversed_pair, first, families[indices], drugs[indices], 0, 0.0125
    )
    reverse_upper = crossed_gain(
        reversed_pair, first, families[indices], drugs[indices], 0, 0.9875
    )
    reverse["CI_97.5pct"] = [
        reverse["lower_one_sided"],
        reverse_upper["lower_one_sided"],
    ]
    reverse["model_mae"] = float(
        np.mean(
            [
                abs(q[chosen] - first)[families[indices] == person].mean()
                for person in np.unique(families[indices])
            ]
        )
    )
    write_json(
        folder / "replicate_reference.json",
        {
            "selected": candidate,
            "site": "OHSU",
            "comparable_repeats": info,
            "difference_vs_first_well": comparison,
            "post_release_reverse_reference_sensitivity": reverse,
            "helsinki": "Public table has one dose value per sample/drug; individual technical replicates unavailable.",
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    evaluate(arg.parse_args().folder)
