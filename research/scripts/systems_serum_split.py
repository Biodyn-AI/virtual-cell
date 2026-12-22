"""Study 754. Training-only library scales for the two MCF7 serum panels."""
import numpy as np

from vhcell.systems_polysomes_context import split_axis as split_axis


def _partition(n, groups, held, q):
    groups = np.asarray(groups)
    if (groups.shape != (n,) or groups.dtype.kind not in 'iu'
            or set(groups) != set(range(4)) or len(held) not in (1, 2)
            or len(set(held)) != len(held) or not set(held) <= set(range(4))
            or q not in (.1, 1.)):
        raise ValueError('Invalid split or sensitivity setting')
    mask = np.isin(groups, held)
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def _values(raw):
    if raw.ndim != 4 or raw.shape[1:3] != (2, 2) or raw.shape[3] not in (2, 4):
        raise ValueError('Expected gene, condition, fraction, replicate')


def _scale(train):
    if not np.isfinite(train).all() or np.any(train < 0):
        raise ValueError('Invalid training measurements')
    if not (train > 0).any(axis=0).all():
        raise ValueError('Library has no positive training measurement')
    return np.nanmedian(np.where(train > 0, train, np.nan), axis=0)


def _features(lower, median, q):
    # The last column replaces log2(probe count) for a single sequencing row.
    t, p = np.moveaxis(np.log2(1 + lower/(q*median)) - np.log2(1+1/q), 1, 0)
    return np.stack((t, p, t-p, lower[:, 0] > 0, lower[:, 1] > 0, np.zeros_like(t)), axis=-1)


def _target(values, median, q):
    # Index the complement explicitly. Subtracting a replicate from a sum can
    # leave rounding artifacts from the reference that must stay hidden.
    levels = np.log2(1 + values/(q*median))
    diff = levels[:, 1] - levels[:, 0]
    index = np.arange(diff.shape[-1])
    changes = np.stack([diff[:, :, index != k].mean(-1) for k in index], axis=-1)
    total, poly = changes[:, 0], changes[:, 1]
    return dict(total=total, poly=poly, y=poly-total), diff[:, 1]-diff[:, 0]


def training(raw, groups, held, q):
    """Only copy training genes, including for two-group inner exclusions."""
    _values(raw)
    train, _ = _partition(len(raw), groups, held, q)
    selected = raw[train]
    median = _scale(selected)
    labels, _ = _target(selected, median, q)
    return dict(indices=train, labels=labels, x=_features(selected[:, 0], median[0], q))


def query(pair, groups, held, q):
    """Input is one lower-serum pair for all genes, with no other assay columns."""
    train, test = _partition(len(pair), groups, held, q)
    if pair.shape != (len(groups), 2) or not np.isfinite(pair).all() or np.any(pair < 0):
        raise ValueError('Expected one valid lower-serum reference pair')
    return dict(indices=test, x=_features(pair[test], _scale(pair[train]), q))


def score(raw, groups, outer, q):
    """Only for the evaluator after forecast release, never model fitting."""
    _values(raw)
    train, test = _partition(len(raw), groups, (outer,), q)
    if not np.isfinite(raw[test]).all() or np.any(raw[test] < 0):
        raise ValueError('Invalid scoring measurements')
    labels, reference = _target(raw[test], _scale(raw[train]), q)
    return dict(indices=test, reference=reference, **labels)


def validation(raw, groups, outer, inner, q):
    """Inner labels for calibration use only the three outer training groups."""
    _values(raw)
    train, _ = _partition(len(raw), groups, (outer, inner), q)
    selected = np.flatnonzero(np.asarray(groups) == inner)
    if not np.isfinite(raw[selected]).all() or np.any(raw[selected] < 0):
        raise ValueError('Invalid validation measurements')
    labels, _ = _target(raw[selected], _scale(raw[train]), q)
    return dict(indices=selected, y=labels['y'])
