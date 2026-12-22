"""Restore drug calibration for a non-IC50 application of the published recommender."""

import io
import sys
import hashlib
import numpy as np
from dependency_expression_cadrres import design, path, pearson_kernel
from superiority_dependency_bridge import inferred_targets


def fit(f):
    hist = np.flatnonzero(f["training"])
    held = np.flatnonzero(~f["training"])
    y = f["y"].astype(float)
    cal = np.array(
        [
            int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 5 == 0
            for i in f["patients"][hist]
        ]
    )
    inferred = inferred_targets(f["aux_x"], f["aux_measured"], f["x"], f["direct"])
    steps = [500, 2000, 10000, 25000, 50000]
    grid = np.arange(0, 1.501, 0.05)
    out = {}

    def kernel(train, query, mode):
        if mode == "all_data":
            return 0.75 * design(f, train, query, "matched") + 0.25 * pearson_kernel(
                inferred, train, query
            )
        return design(f, train, query, mode)

    for mode in ["rna", "matched", "all_data"]:

        def estimate(t, q, obs, epochs):
            med = np.nanmedian(obs, axis=0)
            sd = np.maximum(0.1, np.nanstd(obs, axis=0))
            fit = path(kernel(t, t, mode), kernel(t, q, mode), (obs - med) / sd, epochs)
            return med, {e: p * sd for e, p in fit.items()}

        center, tune = estimate(hist[~cal], hist[cal], y[~cal], steps)
        tuning_losses = []
        weights = []
        for step in steps:
            risks = np.array(
                [
                    np.nanmean(abs(center + w * tune[step] - y[cal]), axis=0)
                    for w in grid
                ]
            )
            shrink = (grid[risks.argmin(0)] + grid[risks.mean(1).argmin()]) / 2
            weights.append(shrink)
            tuning_losses.append(
                np.nanmean(abs(center + shrink * tune[step] - y[cal]), axis=1).mean()
            )
        i = int(np.argmin(tuning_losses))
        chosen = steps[i]
        plain = min(
            steps,
            key=lambda s: np.nanmean(abs(center + tune[s] - y[cal]), axis=1).mean(),
        )
        center, refit = estimate(hist, held, y, sorted(set([chosen, plain])))
        out[mode + "_scaled"] = center + refit[plain]
        out[mode + "_scaled_calibrated"] = center + weights[i] * refit[chosen]
        out[mode + "_epochs"] = np.array([plain, chosen])
        out[mode + "_weights"] = weights[i]
    return dict(patients=f["patients"][held], drugs=f["drugs"], **out)


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as f:
        estimates = fit(f)
    stream = io.BytesIO()
    np.savez_compressed(stream, **estimates)
    sys.stdout.buffer.write(stream.getvalue())
