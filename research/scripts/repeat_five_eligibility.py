"""Technical eligibility only. The outcome channels stay outside the count selection."""
from collections import Counter, defaultdict
import hashlib

import h5py
import numpy as np


VISIBLE = ('CD3', 'CD25', 'CD27', 'CD127', 'CD279')


def at_offsets(dataset, offsets):
    """Ask HDF5 for just the permitted positions in the compressed count vector."""
    source = dataset.id.get_space()
    source.select_elements(np.asarray(offsets, dtype=np.uint64).reshape(-1, 1))
    out = np.empty(len(offsets), dtype=dataset.dtype)
    dataset.id.read(h5py.h5s.create_simple(out.shape), source, out)
    return out


def visible_counts(group, rows, features, columns, *, block=524288):
    """For cell-major sparse arrays find offsets using indices alone, then read counts."""
    names, positions = zip(*columns, strict=True)
    if (set(names)-set(VISIBLE)-{'Hash'} or len(set(positions)) != len(positions)
            or min(positions) < 0 or max(positions) >= features):
        raise ValueError('Invalid technical feature selection')
    lookup = np.full(features, -1, dtype=int)
    lookup[list(positions)] = np.arange(len(positions))
    pointer = group['indptr'][:].astype(np.int64)
    index, values = group['indices'], group['data']
    if (pointer.shape != (rows+1,) or pointer[0] != 0 or (np.diff(pointer) < 0).any()
            or values.shape != (pointer[-1],) or index.shape != values.shape
            or index.dtype.kind not in 'iu' or values.dtype.kind not in 'iu'):
        raise ValueError('Require a cell-major integer sparse dataset')
    out = np.zeros((rows, len(names)), dtype=np.int64)
    seen = np.zeros(out.shape, dtype=bool)
    for start in range(0, len(index), block):
        ids = index[start:start+block]
        if ids.min() < 0 or ids.max() >= features:
            raise ValueError('Feature outside the dictionary')
        allowed = lookup[ids]
        keep = np.flatnonzero(allowed >= 0)
        if not len(keep):
            continue
        offsets = start+keep
        r = np.searchsorted(pointer, offsets, side='right')-1
        c = allowed[keep]
        if seen[r, c].any() or len(np.unique(r*len(names)+c)) != len(keep):
            raise ValueError('Duplicate sparse measurement')
        seen[r, c] = True
        out[r, c] = at_offsets(values, offsets)
    if out.min() < 0:
        raise ValueError('Invalid count')
    return out


def assign(counts, pairs, *, strict=False):
    """Use all sample codes, including ineligible controls, before filtering people."""
    if (counts.ndim != 2 or counts.shape[1] < 3 or counts.dtype.kind not in 'iu'
            or counts.min() < 0):
        raise ValueError('Require at least three hashtag count channels')
    codes = np.full((counts.shape[1], counts.shape[1]), -1, dtype=int)
    for i, (a, b) in enumerate(pairs):
        if min(a, b) < 0 or max(a, b) >= len(codes) or a == b or codes[a, b] >= 0:
            raise ValueError('Hash pairs must be unique and unordered')
        codes[a, b] = codes[b, a] = i
    h = counts.astype(np.int64)
    order = np.argsort(h, axis=1)[:, -3:]
    third, second, first = np.take_along_axis(h, order, axis=1).T
    minimum, ratio, fraction = (20, 5, 8) if strict else (10, 3, 7)
    clear = ((second >= minimum) & (second >= ratio*(third+1))
             & (10*(first+second) >= fraction*h.sum(1)))
    assigned = codes[order[:, 2], order[:, 1]]
    return np.where(clear, assigned, -1), clear


def specimens(rows):
    """Exclude cross-pool participants before choosing a single specimen by hash."""
    by_person = defaultdict(set)
    for person, specimen, pool in rows:
        by_person[person].add((pool, specimen))
    selected = set()
    for items in by_person.values():
        if len({pool for pool, _ in items}) == 1:
            selected.add(min(items, key=lambda x: hashlib.sha256(('364/'+x[1]).encode()).digest()))
    return selected


def massachusetts(person, sample, channel, measured, visible, minimum=896):
    """Count eligible people per literal channel, including all rows in the exclusion."""
    items = defaultdict(set)
    eligible = Counter()
    for p, s, c, m, v in zip(person, sample, channel, measured, visible, strict=True):
        if p < 0:
            continue
        items[p].add((c, s))
        eligible[p] += int(m and v)
    groups = Counter()
    for p, records in items.items():
        if len(records) == 1 and eligible[p] >= minimum:
            c, s = next(iter(records))
            if min(c, s) >= 0:
                groups[c] += 1
    return sorted(groups.values())
