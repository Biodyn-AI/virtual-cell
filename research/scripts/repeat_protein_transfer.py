"""Generate deployable calibrated protein predictions from archived protein/RNA matrices."""

import argparse
from pathlib import Path
import numpy as np
from repeat_protein import fill
from repeat_protein_fresh import (
    fit,
    group_coefficients,
    local,
    residual_features,
    standardized,
    NOMINEE,
)


def pooled_stack(source, query):
    feat, _, historical = residual_features(source, query)
    observed = np.isfinite(historical).any(-1)
    combined = np.concatenate([feat[:, :, :1], fill(historical)], -1)
    c = query["cal"]
    y, mu, scale = standardized(np.where(observed[c], query["y"], np.nan))
    prior = group_coefficients(combined[c], y, np.zeros(len(mu), int))
    return mu + scale * local(y, combined[c], combined[~c], prior, 12)


def predict(source_path, query_path, output, development):
    source = dict(np.load(source_path))
    q = dict(np.load(query_path))
    np.testing.assert_array_equal(source["target"], q["target"])
    if set(source["families"]) & set(q["families"]):
        raise ValueError("Query donors were fit in the source cohort")
    if len(np.unique(q["families"])) != len(q["families"]):
        raise ValueError("Repeated query donor")
    if not q["cal"].any() or q["cal"].all():
        raise ValueError("Both calibration and inference donors are required")
    if q["y"].shape != (q["cal"].sum(), len(q["target"])):
        raise ValueError("Supply calibration rows only")
    forecasts = {"direct_stack_pooled": pooled_stack(source, q)}
    if development:
        dev = [dict(np.load(p)) for p in development]
        for d in dev:
            np.testing.assert_array_equal(source["target"], d["target"])
            if set(d["families"]) & (set(q["families"]) | set(source["families"])):
                raise ValueError("Development donors overlap")
        forecasts[NOMINEE] = fit(source, dev, q)[NOMINEE]
    np.savez_compressed(
        output, **forecasts, target=q["target"], families=q["families"][~q["cal"]]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--development", nargs="*", type=Path)
    a = p.parse_args()
    predict(a.source, a.query, a.output, a.development)
