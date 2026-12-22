"""Export reusable coefficients and verify the 360 withheld MCF10A kinase predictions."""

import argparse
import gzip
import json
from pathlib import Path
import warnings

import numpy as np

from acute_signal_transfer import features, read_inputs
from predict_acute_signal import CONDITIONS, predict


def export(directory, results):
    basal, subtypes, receptors, assays = read_inputs(directory)
    with gzip.open(results / "acute_signal_pooling.json.gz", "rt") as stream:
        pooling = json.load(stream)
    small = {"fits": {}, "MCF10A_profile": {}, "omitted_training_cell": "MCF 10A"}
    maximum_difference = 0.0
    for assay, (observed, controls) in assays.items():
        small["fits"][assay] = {}
        profile = dict(
            subtype=subtypes["MCF 10A"],
            controls=controls["MCF 10A"],
            abundances={
                k: v for k, v in basal["MCF 10A"].items() if isinstance(v, (float, int))
            },
        )
        small["MCF10A_profile"][assay] = profile
        for row in pooling[assay]["rows"]:
            if row["cell"] != "MCF 10A" or row["split"] != "leave_cell":
                continue
            ligand, marker = row["ligand"], row["marker"]
            conds = [(ligand, d, t, marker) for d, t in CONDITIONS]
            donors = sorted(
                d
                for d, values in observed.items()
                if d != "MCF 10A" and all(c in values for c in conds)
            )
            y = np.array([[observed[d][c] for c in conds] for d in donors])
            fields = {
                "basal": [],
                "receptor": [*receptors[ligand], "Akt" if marker == "pAkt" else "ERK"],
                "all_basal": sorted(basal[donors[0]]),
            }
            block = {"donor_choice": row["donor_choice"], "fits": {}}
            for model, names in fields.items():
                x = np.array(
                    [
                        features(d, marker, controls, basal, subtypes, names, [])
                        for d in donors
                    ],
                    dtype=float,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    med = np.nan_to_num(np.nanmedian(x, axis=0))
                x = np.where(np.isfinite(x), x, med)
                center, scale = x.mean(axis=0), x.std(axis=0)
                scale[scale < 1e-9] = 1.0
                z = (x - center) / scale
                penalty, share = row["options"][model]
                intercepts = y.mean(axis=0)
                slopes = np.linalg.solve(
                    z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (y - intercepts)
                )
                slopes = (
                    slopes * (1 - share) + slopes.mean(axis=1, keepdims=True) * share
                )
                block["fits"][model] = dict(
                    fields=names,
                    median=med.tolist(),
                    center=center.tolist(),
                    scale=scale.tolist(),
                    coefficients=slopes.T.tolist(),
                    intercepts=intercepts.tolist(),
                )
            predictions = predict(block, profile, marker)
            maximum_difference = max(
                maximum_difference,
                *(
                    max(abs(np.array(v) - row["scores"][m]))
                    for m, v in predictions.items()
                ),
            )
            small["fits"][assay].setdefault(ligand, {})[marker] = block
    if maximum_difference > 1.0e-11:
        raise ValueError("Compact forecasts disagree with held-line estimates")
    small["maximum_frozen_score_difference"] = maximum_difference
    return small


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_dir", type=Path)
    cli.add_argument("results", type=Path)
    args = cli.parse_args()
    r = export(args.source_dir, args.results)
    (args.results / "acute_signal_coefficients.json.gz").write_bytes(
        gzip.compress(json.dumps(r, sort_keys=True, allow_nan=False).encode(), mtime=0)
    )
    print(r["maximum_frozen_score_difference"])
