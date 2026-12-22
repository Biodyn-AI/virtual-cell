"""Experimental glucose-tracer citrate reconstruction, returned in M+0 through M+6 order."""
import argparse
import json
from pathlib import Path

import numpy as np
from scripts.citrate1130 import anchor, dilute


def predict(values, instrument=False):
    x = np.asarray(values, float)
    if x.shape not in ((9,), (10,)) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Supply nine or ten finite fractions")
    for profile in (x[:4], x[4:9]):
        if abs(profile.sum()-1.) > 1e-9 or profile[1:].sum() <= 0.:
            raise ValueError("Both input profiles must sum to one and have positive labeled mass")
    if len(x) == 9:
        # The full 92-row source fit is the Melbourne fold in the frozen receipt.
        m = dilute(x[None, :], .68, instrument)[0, 1:].sum()
        x = np.r_[x, m]
    elif x[-1] <= 0.:
        raise ValueError("Measured citrate must have positive labeled mass")
    return np.r_[1-x[-1], anchor(x[None, :], instrument)[0]].tolist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("json_array", type=Path)
    cli.add_argument("--assay", required=True, choices=["direct", "tbdms-261-419-459"])
    args = cli.parse_args()
    print(json.dumps(predict(json.loads(args.json_array.read_text()), args.assay != "direct")))
