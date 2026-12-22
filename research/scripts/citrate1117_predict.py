"""Reconstruct the six measured positive channels with the frozen 1117 ratio."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.citrate1117 import mechanism


def predict(values, instrument):
    """Pass two unit-sum vectors in M+k order, then positive citrate fraction."""
    row = np.asarray(values, float)
    if row.shape != (10,) or not np.isfinite(row).all() or row.min() < 0 or row.max() > 1:
        raise ValueError("Supply 10 finite nonnegative fractions")
    for group in (row[:4], row[4:9]):
        if abs(group.sum() - 1.) > 1.e-9 or group[1:].sum() <= 0.:
            raise ValueError("Each precursor profile must sum to one with a positive labeled fraction")
    if row[-1] <= 0. or not isinstance(instrument, bool):
        raise ValueError("Require a positive citrate fraction and boolean instrument option")
    profile, _ = mechanism(row[None], 2. ** (6 / 8), instrument)
    return profile[0].tolist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("json_array", type=Path)
    cli.add_argument("--assay", required=True, choices=["direct", "tbdms-261-419-459"])
    args = cli.parse_args()
    print(json.dumps(predict(json.loads(args.json_array.read_text()), args.assay != "direct")))
