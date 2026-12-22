"""Verify all 27 opened PBMC panels and recover reference predictions for model development."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_evaluate import validate
from scripts.repeat_surface_fusion import error_gram
from scripts.repeat_surface_score import pair_indices

SITES = ("FredHutch", "Novartis")
ORIGINAL = Path("results/repeat_surface_protein_scores.json.gz")


def cache(source, dest):
    reports = json.loads(gzip.decompress(ORIGINAL.read_bytes()))["sites"]
    banks = json.loads((source/"banks.json").read_bytes())
    names = banks["methods"]
    if len(names) != 59 or banks["nominee"] != "panel":
        raise ValueError("This audit only accepts the opened 27-donor benchmark")
    i, j = pair_indices(len(names))
    methods = names + [names[k]+"+"+names[l] for k, l in zip(i, j)]
    dest.mkdir(exist_ok=True, parents=True)
    for site, count in zip(SITES, (11, 16)):
        study = reports[site]
        if len(study["donor_ids"]) != count:
            raise ValueError(site)
        positions = [methods.index(m) for m in study["methods"]]
        assert len(positions) == 1712
        matrices = []
        for sample in study["donor_ids"]:
            raw = source/"calibration"/f"{sample}.npz"
            ids, labels, cdf = validate(source, raw)
            assert labels == names
            assert hashlib.sha256(cdf.tobytes()).hexdigest() == banks[sample]
            with np.load(raw) as ref, np.load(source/"outcomes"/raw.name) as actual:
                np.testing.assert_array_equal(actual["ids"], ids)
                gram = error_gram(cdf, actual["y"])
                matrices.append(gram)
                # The original forecast array can be memory-mapped independently of the labels.
                np.save(dest/f"{sample}.npy", cdf)
                np.savez(dest/raw.name, ids=ids, x=ref["x"], y=ref["y"],
                         query=ref["query"], observed=actual["y"])
            print("Checked", sample, flush=True)
        gram = np.stack(matrices)
        individual = np.diagonal(gram, axis1=-2, axis2=-1)
        paired = (individual[:, :, i] + individual[:, :, j] + 2*gram[:, :, i, j]) / 4
        full = np.concatenate((individual, paired), axis=-1)
        np.testing.assert_allclose(full[:, :, positions], study["per_marker_scores"], atol=1e-12, rtol=0.)
        np.testing.assert_allclose(full.mean(1)[:, positions], study["scores"], atol=1e-12, rtol=0.)
        np.savez_compressed(dest/f"{site}.npz", gram=gram, donors=study["donor_ids"],
                            scores=full.mean(1), names=names, methods=methods, original=positions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    cache(args.source, args.dest)
