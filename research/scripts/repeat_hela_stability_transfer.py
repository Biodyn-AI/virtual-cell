"""Paired error comparisons for transfer of published RNA-stability predictions."""

import numpy as np


def compare_losses(losses, names, earlier, pairs, candidates, units, draws=16384, seed=76501):
    """Resample whole units, retaining the gene-weighted mean for unequal blocks."""
    losses = np.asarray(losses, dtype=float)
    if losses.shape != (len(units), len(names)) or not len(units) or not np.isfinite(losses).all():
        raise ValueError("Expected finite gene-by-method errors aligned with sampling units")
    if not earlier or set(earlier) & set(candidates) or len(set(names)) != len(names):
        raise ValueError("The reference field and new candidates must be distinct")
    blocks, membership, sizes = np.unique(units, return_inverse=True, return_counts=True)
    sums = np.zeros((len(blocks), len(names)))
    np.add.at(sums, membership, losses)
    lookup = {name: index for index, name in enumerate(names)}
    left = [lookup[a] for a, _ in pairs]
    right = [lookup[b] for _, b in pairs]
    rivals = [lookup[name] for name in earlier]
    targets = [lookup[name] for name in candidates]

    def differences(means):
        best = means[:, rivals].min(axis=1, keepdims=True)
        return np.column_stack((means[:, right] - means[:, left], best - means[:, targets]))

    rng = np.random.default_rng(seed)
    probs = np.full(len(blocks), 1 / len(blocks))
    samples = []
    for start in range(0, draws, 128):
        weights = rng.multinomial(len(blocks), probs, size=min(128, draws-start)).astype(float)
        samples.append(differences((weights @ sums) / (weights @ sizes)[:, None]))
    estimates = differences(losses.mean(axis=0, keepdims=True))[0]
    intervals = np.quantile(np.vstack(samples), [.025, .975], axis=0).T
    records = [dict(gain=float(mean), interval=interval.tolist())
               for mean, interval in zip(estimates, intervals, strict=True)]
    return {"units": len(blocks), "draws": draws,
            "paired": {f"{a} vs {b}": records[i] for i, (a, b) in enumerate(pairs)},
            "best_earlier": dict(zip(candidates, records[len(pairs):], strict=True))}
