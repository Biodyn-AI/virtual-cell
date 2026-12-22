"""Sensitivity of the planned paired comparisons to sampling drugs sharing an annotated target."""

import argparse
import json
from pathlib import Path
import numpy as np


def gene_uncertainty(folder):
    with np.load(folder / "forecasts.npz") as f, np.load(folder / "held.npz") as held:
        prediction = dict(zip(f["names"], f["forecasts"]))
        y = held["observed"]
        np.testing.assert_array_equal(held["drugs"], f["drugs"])
        ix = f["targets"]
    valid = np.isfinite(y)
    drugs = len(np.unique(ix))
    n = len(y)
    rng = np.random.default_rng(625)
    donors = rng.multinomial(n, [1 / n] * n, 4000)
    genes = rng.multinomial(drugs, [1 / drugs] * drugs, 4000)
    # Copying the same gene weight to all its inhibitors preserves the within-gene treatment correlation.
    wg = genes[:, ix]
    counts = wg @ valid.T
    out = {}
    for k in [
        "sham_coupled",
        "global",
        "no_target_rna_coupled",
        "prior_coupled",
        "unsigned_coupled",
    ]:
        delta = np.nan_to_num(
            abs(y - prediction[k]) - abs(y - prediction["coupled_expression"]), nan=0.0
        )
        rows = (wg @ delta.T) / np.maximum(counts, 1)
        res = (rows * donors).sum(1) / n
        out[k] = dict(
            donor_and_target_ci=np.quantile(res, [0.025, 0.975]).tolist(),
            targets_only_ci=np.quantile(rows.mean(1), [0.025, 0.975]).tolist(),
        )
    (folder / "target_cluster_sensitivity.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    gene_uncertainty(a.folder)
