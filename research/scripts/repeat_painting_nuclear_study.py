"""Seal reduced-channel predictions using only measured cell-body calibrators."""

import numpy as np
from repeat_painting_nuclear import estimate_nuclei


def finite_mean(x):
    count = np.isfinite(x).sum(0)
    return np.divide(
        np.nansum(x, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0
    )


def tables(z, sites, donors):
    if len(donors) != 1:
        raise ValueError("This input budget specifies one donor")
    donor = finite_mean(z[f"profile{donors[0]}"])
    anchors = z["anchor"]
    ids = z["ids"]
    out = {}
    settings = {}
    for s in sites:
        p = z[f"profile{s}"]
        if np.isfinite(p[:, ~anchors]).any():
            raise ValueError("Receiving held full-cell data present")
        y = finite_mean(p)[:, :8]
        n = finite_mean(z[f"nuclei{s}"])
        coords = finite_mean(z[f"coords{s}"])
        # Plate membership is known from the layout. Use the first recorded plate for
        # a repeated target, while retaining the complete replicate list for uncertainty.
        assigned = np.isfinite(z[f"coords{s}"]).all(2)
        groups = np.array(z[f"plates{s}"])[np.argmax(assigned, axis=0)]
        ok = (
            np.isfinite(donor).all(1)
            & np.isfinite(n).all(1)
            & np.isfinite(coords).all(1)
        )
        a = anchors & ok & np.isfinite(y).all(1)
        h = ~anchors & ok
        # Shuffle nuclear observations within the original physical receiving plate.
        indices = np.arange(h.sum())
        rng = np.random.default_rng(864)
        for group in np.unique(groups[h]):
            ix = np.flatnonzero(groups[h] == group)
            if len(ix) > 1:
                indices[ix] = np.roll(ix, rng.integers(1, len(ix)))
        pred, pars = estimate_nuclei(
            donor[a],
            n[a],
            groups[a],
            y[a],
            np.tile(donor[h], (2, 1)),
            np.concatenate([n[h], n[h][indices]]),
            np.tile(groups[h], 2),
        )
        keys = sorted(pred)
        size = h.sum()
        out[f"labels{s}"] = np.array(keys)
        out[f"ids{s}"] = ids[h]
        out[f"anchors{s}"] = ids[a]
        out[f"values{s}"] = np.stack([pred[k][:size] for k in keys], axis=1)
        out[f"shuffle{s}"] = pred["coupled_shape"][size:]
        out[f"permutation{s}"] = indices
        settings[str(s)] = pars
    return out, settings
