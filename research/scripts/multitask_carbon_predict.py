"""Forecast labeled metabolite fractions at 24 h from named six-hour observations."""
import argparse
import csv
from pathlib import Path

import numpy as np

from metabolic_lactate_isotope import isotope_fractions
from multitask_carbon import METABOLITES, project_profiles
from multitask_amino import AMINO
from vhcell.landmark_transfer import LandmarkTransfer


PANELS = {"glucose-tca": ("G", METABOLITES), "glutamine-tca": ("Q", METABOLITES),
          "glucose-amino": ("G", AMINO)}


def columns(panel, hour):
    tracer, blocks = PANELS[panel]
    return [f"{compound}{tracer}{hour}m{j}" for compound, s in blocks.items() for j in range(s.stop - s.start)]


def read_samples(path, panel):
    required = columns(panel, 6)
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        headers = rows.fieldnames or []
        if len(set(headers)) != len(headers) or set(headers) != {"sample_id", *required}:
            raise ValueError(f"Expected sample_id and exactly these labeled six-hour fractions: {required}")
        names, values = [], []
        for row in rows:
            sample = row["sample_id"].strip()
            if not sample or sample in names or None in row:
                raise ValueError("Each record requires a unique sample ID and the named pilot columns")
            names.append(sample)
            values.append([float(row[k]) for k in required])
    if not values:
        raise ValueError("The input contains no samples")
    array = np.asarray(values)
    blocks = PANELS[panel][1]
    profiles = np.hstack([isotope_fractions(array[:, s]) for s in blocks.values()])
    if not np.isfinite(profiles).all():
        raise ValueError("Each metabolite must have a complete distribution summing to one or 100 within 5%")
    return names, profiles


def predict(folder, panel, method, early):
    tracer, blocks = PANELS[panel]
    if method == "pooled-change":
        if panel == "glucose-amino":
            raise ValueError("The pooled two-tracer model covers citrate, fumarate and malate")
        model = LandmarkTransfer.load(folder / "pooled_change.npz")
        features = np.column_stack((early, np.full(len(early), int(tracer == "Q"))))
        return project_profiles(early + model.predict(features), blocks)
    if method == "transition":
        with np.load(folder / f"{panel}_transition.npz") as fit:
            return early @ fit["matrix"]
    model = LandmarkTransfer.load(folder / f"{panel}_{method}.npz")
    return project_profiles(model.predict(early) + (early if method == "shared-change" else 0), blocks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("method", choices=("shared", "shared-change", "pooled-change", "transition"))
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "weights")
    args = p.parse_args()
    ids, early = read_samples(args.inputs, args.panel)
    forecast = predict(args.models, args.panel, args.method, early)
    with args.output.open("w", newline="") as stream:
        out = csv.writer(stream, delimiter="\t")
        out.writerow(["sample_id", *columns(args.panel, 24)])
        out.writerows([name, *row] for name, row in zip(ids, forecast))
