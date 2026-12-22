"""Return the two deployable, frozen conditional morphology predictions using only measured calibrators."""

import argparse
import io
import sys
import warnings
import numpy as np
from repeat_painting_alignment_confirm import execute


def deploy(z, donor, receivers):
    forecasts = execute(z, receivers, donor)
    out = {}
    for s in receivers:
        names = forecasts[f"labels{s}"].tolist()
        v = forecasts[f"values{s}"]
        out[f"ids{s}"] = forecasts[f"ids{s}"]
        out[f"anchors{s}"] = forecasts[f"anchors{s}"]
        out[f"features{s}"] = z["features"][:8]
        for k in ("alignment_stack", "feature_specific_stack"):
            out[f"{k}{s}"] = v[:, names.index(k)]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor", type=int, required=True)
    p.add_argument("--receivers", nargs="+", type=int, required=True)
    a = p.parse_args()
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = deploy(z, a.donor, a.receivers)
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    sys.stdout.buffer.write(b.getvalue())
