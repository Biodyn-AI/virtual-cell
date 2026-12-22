"""Extend the original percentile training sample with disjoint blocks per participant."""
import numpy as np


def _size(cells):
    if (cells.ndim != 2 or cells.shape[1] != 13 or len(cells) < 256 or cells.dtype.kind not in 'iuf'
            or not np.isfinite(cells).all() or cells.min() < 0 or cells.max().item() >= 2**63
            or (cells.dtype.kind == 'f' and not np.equal(cells, np.floor(cells)).all())):
        raise ValueError('Require at least 256 rows of 13 nonnegative integer counts per participant')
    return len(cells) // 256


def partition(panels, mass):
    """Keep the original first block for each person and split their sampling mass equally."""
    mass = np.asarray(mass, dtype=np.float64)
    if (not panels or mass.shape != (len(panels),) or not np.isfinite(mass).all()
            or mass.min() < 0 or not np.isclose(mass.sum(), 1., rtol=0., atol=1e-8)):
        raise ValueError('Require one nonnegative mass per participant, summing to one')
    counts = np.array([_size(cells) for cells in panels.values()], dtype=np.int64)
    x = np.empty((counts.sum(), 256, 6), dtype=np.int64)
    y = np.empty_like(x)
    owners = np.empty(len(x), dtype=np.int64)
    first = np.random.default_rng(22601)
    start = len(panels)
    for i, cells in enumerate(panels.values()):
        # Match repeat_percentile_learning.select exactly. Only row IDs enter either draw.
        original = first.choice(len(cells), 256, replace=False)
        remaining = np.ones(len(cells), dtype=bool)
        remaining[original] = False
        extra = np.random.default_rng(22901+i).permutation(np.flatnonzero(remaining))
        ids = np.concatenate((original, extra[:256*(counts[i]-1)]))
        if np.bincount(ids).max() != 1:
            raise ValueError('Repeated row within a participant')
        stop = start + counts[i] - 1
        positions = np.r_[i, start:stop]
        blocks = cells[ids].reshape(counts[i], 256, 13)
        x[positions] = blocks[:, :, [0, 1, 2, 3, 5, 6]]
        y[positions] = blocks[:, :, 7:]
        owners[positions] = i
        start = stop
    weights = (mass / counts)[owners]
    return x, y, weights, owners
