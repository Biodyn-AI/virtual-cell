"""Reevaluate the preregistered Helsinki workbook-scale sensitivity with each sealed method field."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_matrix_viability_repeat_score import verify_release
from repeat_matrix_viability_score import assess, collect


def evaluate(root):
    verify_release(root)
    ids, bank, _ = collect(root, "Helsinki")
    with np.load(root / "Helsinki_inputs.npz") as source:
        query = ~source["anchor"]
        if not np.array_equal(ids, source["ids"][query]):
            raise ValueError("Unmatched physical inputs")
        metadata = {
            key: source[key][query] for key in ("pair", "line", "experiment", "plate")
        }
    with np.load(root / "Helsinki_truth.npz") as late:
        if not np.array_equal(ids, late["ids"]):
            raise ValueError("Unmatched released outcomes")
        observed = late["y"]
    output = {}
    for book in np.unique(metadata["experiment"]):
        cases = (metadata["experiment"] == book) & np.isfinite(observed)
        output[book] = {"available": int(cases.sum())}
        for field, prefixes in (
            ("original", ("published_surface/", "published_rescue/")),
            ("expanded", ("published_rescue/",)),
            ("rescue", ("published_surface/",)),
            ("all", ()),
        ):
            models = {n: p for n, p in bank.items() if not n.startswith(prefixes)}
            complete = cases & np.isfinite(np.column_stack(list(models.values()))).all(
                axis=1
            )
            output[book][field] = assess(
                {n: p[complete] for n, p in models.items()},
                observed[complete],
                {k: v[complete] for k, v in metadata.items()},
                "Helsinki",
                6000,
            )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    args = cli.parse_args()
    file = args.stage / "normalization_source_scores.json"
    file.write_text(json.dumps(evaluate(args.stage), indent=2, allow_nan=False) + "\n")
