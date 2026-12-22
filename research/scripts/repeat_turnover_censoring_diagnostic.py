"""Measure the effect of replacing missing early isotope ratios in already released studies."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
from repeat_turnover_graph_score import aggregate, bootstrap


def analyze(root, external, site):
    with (
        np.load(root / "censoring" / f"{site}_features.npz") as z,
        np.load(external / f"{site}_truth.npz") as truth,
    ):
        lookup = {k: i for i, k in enumerate(truth["ids"])}
        fit = z["fit"]
        idx = np.flatnonzero(~z["role"])
        target = truth["late"][[lookup[k] for k in z["ids"][idx]]]
        good = np.isfinite(target).any(1)
        idx = idx[good]
        target = target[good]
        target = target[:, np.isfinite(target).any(0)]
        a = z["x"][:, 0]
        b = z["censored"]
        y = z["y"]

        def isotonic(q):
            return (
                IsotonicRegression(out_of_bounds="clip")
                .fit(q[fit], y[fit])
                .predict(q[idx])
            )

        pairs = [
            ("kinetic", z["baseline"][idx], z["kinetic"][idx]),
            ("target_calibrated_isotonic", isotonic(a), isotonic(b)),
        ]
        out = dict(
            genes=len(idx),
            changed=int((abs(a[idx] - b[idx]) > 1e-8).sum()),
            mean_raw_6h=float(a[idx].mean()),
            mean_channel_corrected_6h=float(b[idx].mean()),
        )
        genes = np.arange(len(idx))
        for label, old, new in pairs:
            v = np.c_[new, old]
            mae = aggregate(v, target, genes)
            uncertainty = bootstrap(v, target, genes, z["ids"][idx], 0, 6000)
            out[label] = dict(
                raw=float(mae[1]),
                corrected=float(mae[0]),
                gain=float(mae[1] - mae[0]),
                paired95=uncertainty["ci95"],
            )
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("external", type=Path)
    a = p.parse_args()
    out = {site: analyze(a.root, a.external, site) for site in ("swiss", "dundee")}
    (a.root / "censoring/released_site_diagnostic.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
