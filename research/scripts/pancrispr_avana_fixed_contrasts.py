"""Describe the registered fixed comparator after the Avana primary analysis."""

import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from pancrispr_avana_score import bootstrap_weights, write


def contrasts(study):
    d = json.loads((study / "scores.json").read_text())
    anchor = "project__both_shifts"
    names = [k for k in d["ranking"] if k != anchor]
    ref = np.array(d["metrics"][anchor]["by_donor"])
    delta = np.array([d["metrics"][k]["by_donor"] for k in names]) - ref
    tissue = np.array(d["tissues"])
    groups = [np.flatnonzero(tissue == k) for k in np.unique(tissue)]
    # For equal-tissue sensitivity, stratify within each tissue and give each
    # tissue the same total weight even when it contains only one donor.
    rng = np.random.default_rng(81573)
    wt = np.zeros((10000, len(tissue)))
    for group in groups:
        wt[:, group] = (
            rng.multinomial(len(group), np.ones(len(group)) / len(group), size=10000)
            / len(group)
            / len(groups)
        )
    draws = {
        "patients": bootstrap_weights(len(ref)) @ delta.T,
        "equal_tissue": wt @ delta.T,
    }
    record = {}
    for name, prefix in [
        ("all", None),
        ("published", ("goloco_", "symmetric_authored")),
        ("modern", ("refit_published_RF", "symmetric_modern_RF")),
        ("ridge", ("ridge_",)),
    ]:
        candidates = np.array(
            [i for i, k in enumerate(names) if prefix is None or k.startswith(prefix)]
        )
        j = candidates[np.argmin(delta[candidates].mean(1))]
        record[name] = dict(
            best=names[j],
            n=len(ref),
            gain=float(delta[j].mean()),
            wins=int((delta[j] > 0).sum()),
            intervals={
                k: np.quantile(v[:, candidates].min(1), [0.025, 0.975]).tolist()
                for k, v in draws.items()
            },
        )
    return dict(
        candidate=anchor,
        interpretation="Secondary comparisons for the registered fixed-translation comparator, summarized after outcome access.",
        groups=record,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with threadpool_limits(3):
        write(args.output, contrasts(args.study))
