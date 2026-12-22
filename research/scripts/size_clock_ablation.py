"""Test whether calibration or the cell-size measurement explains cross-study timing gains."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from size_division_transfer import conditional_sample, distribution_summary


def compare(fit_path, prefix_path):
    fit = json.loads(gzip.decompress(fit_path.read_bytes()))
    if hashlib.sha256(prefix_path.read_bytes()).hexdigest() != fit["hashes"][prefix_path.name]:
        raise ValueError("Changed input prefix")
    inputs = json.loads(gzip.decompress(prefix_path.read_bytes()))
    grid = (np.arange(501) + .5) / 501
    for line, output in fit["lines"].items():
        ref = {k: np.array(v) for k, v in output['fits'].items()}
        for tag, batch in output["batches"].items():
            stage = inputs[line]["batches"][tag]
            for row in stage["obs"]:
                rank, g1, ratio = row
                age = stage["clock"]
                for name, use_size, use_phase in (("age",False,False),("size",True,False),
                                                 ("phase",False,True),("size_phase",True,True)):
                    a, b = [conditional_sample(ref[k], rank, g1, age, size=use_size, phase=use_phase)
                            for k in ("Liu","local")]
                    a, b = np.quantile(a,grid), np.quantile(b,grid)
                    # Compare mixing whole distributions with averaging their quantiles.
                    methods = {"mix_" + name: np.r_[a,b], "mean_quantiles_" + name: (a+b)/2.}
                    for method, values in methods.items():
                        batch["methods"].setdefault(method, []).append(distribution_summary(values))
                # A locally centered donor preserves relative size effects from Liu and
                # gives every cell the receiving calibration cohort's median timing.
                donor = ref["Liu"].copy()
                ratio = np.median(ref["local"][:, 2]) / np.median(donor[:, 2])
                donor[:, 1:3] *= ratio
                aligned = conditional_sample(donor, rank, g1, age, size=True, phase=True)
                batch["methods"].setdefault("Liu_local_clock", []).append(distribution_summary(aligned))
    return fit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit","prefix","output"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    write_json(a.output, compare(a.fit,a.prefix))
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
