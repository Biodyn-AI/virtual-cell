"""Rotation-invariant histories and pilot-only shrinkage for division risk."""
import numpy as np


def summarize(seq, mask):
    """Measure changes toward the present. Index zero is the current observation."""
    if (seq.shape != (len(seq), 17, 4) or mask.shape != seq.shape[:2] or mask.dtype != bool
            or not mask[:, :5].all() or (mask[:, 1:] & ~mask[:, :-1]).any()
            or not np.isfinite(seq).all()):
        raise ValueError('Require continuous histories of at least two hours')
    features = np.zeros((len(seq), 56), dtype=np.float32)
    for start in range(0, 16, 4):
        # Work on four half-hour steps at a time to bound memory on large pilots.
        window = seq[:, start:start+5].astype(np.float64)
        steps = window[:, :-1]-window[:, 1:]
        speed = np.hypot(steps[:, :, 2], steps[:, :, 3])
        if start == 0:
            features[:, 0:12:3] = steps[:, :, 0]
            features[:, 1:12:3] = steps[:, :, 1]
            features[:, 2:12:3] = speed
        area, shape = window[:, :, 0], window[:, :, 1]
        delta = window[:, 0]-window[:, -1]
        span = np.hypot(delta[:, 2], delta[:, 3])
        offset = 12 + 11*(start//4)
        block = features[:, offset:offset+11]
        block[:, 0] = 1.
        block[:, 1:3] = delta[:, :2]
        block[:, 3] = area[:, 0]-area.max(1)
        block[:, 4] = shape[:, 0]-shape.min(1)
        block[:, 5] = speed[:, 0]-speed[:, -1]
        block[:, 6] = span
        block[:, 7] = speed.mean(1)
        block[:, 8] = span/np.maximum(speed.sum(1), 1.e-8)
        block[:, 9] = np.ptp(area, axis=1)
        block[:, 10] = np.ptp(shape, axis=1)
        block[~mask[:, start+4]] = 0.
    return features


def rotate(features, field, hour, age):
    """Exchange whole older histories while retaining each cell's recent movement."""
    keys = [field, hour, np.floor(age/4.), features[:, 12::11].sum(1)]
    order = np.lexsort(keys[::-1])
    changes = np.zeros(len(order)-1, dtype=bool)
    for key in keys:
        changes |= np.diff(key[order]) != 0
    starts = np.r_[0, 1+np.flatnonzero(changes)]
    source = np.roll(order, 1)
    source[starts] = order[np.roll(starts, -1)-1]
    shifted = features.copy()
    shifted[order, 23:] = features[source, 23:]
    return shifted


def incidence(hour, lag):
    """Each split can contribute at most one positive at even hours."""
    on_grid = (hour % 2) == 0
    if hour.ndim != 1 or hour.shape != lag.shape or not on_grid.any():
        raise ValueError('Need aligned pilot decisions with a nonempty two-hour grid')
    event = lag > 0
    return int(event[on_grid].sum()), int(event.sum()), float(event[on_grid].mean())


def regularize(risk, count, rate):
    """Limit the influence of a fit supported by very few pilot events."""
    if count < 0 or not 0 <= rate <= 1 or not np.all((risk >= 0) & (risk <= 1)):
        raise ValueError('Need probabilities and a nonnegative event count')
    return (count*risk + 64.*rate)/(count+64.)
