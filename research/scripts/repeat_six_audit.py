"""Reconstruct selected six-panel counts directly from Cell Ranger CSC columns."""
import h5py
import numpy as np


PANEL = 'CD3 CD25 CD27 CD45RO CD127 CD279 CD4 CD8 CD14 CD19 CD56 CD45RA'.split()


def antibody_rows(group, site, markers):
    labels = {'RAG': PANEL, 'Osaka': 'CD3 CD25 CD27 CD45RO CD127 PD-1 CD4 CD8a CD14 CD19 CD56 CD45RA'.split()}
    if site not in labels or any(k not in PANEL for k in markers):
        raise ValueError('Unknown assay or antibody')
    names = group['features/name'].asstr()[:]
    kinds = group['features/feature_type'].asstr()[:]
    if names.ndim != 1 or names.shape != kinds.shape:
        raise ValueError('Inconsistent feature metadata')
    matches = {name: [] for name in labels[site]}
    for row, (name, kind) in enumerate(zip(names, kinds)):
        if kind == 'Antibody Capture' and name in matches:
            matches[name].append(row)
    if any(len(rows) != 1 for rows in matches.values()):
        raise ValueError('Ambiguous or missing antibody row')
    mapping = dict(zip(PANEL, (matches[key][0] for key in labels[site])))
    lookup = np.full(len(names), -1, dtype=int)
    for i, marker in enumerate(markers):
        lookup[mapping[marker]] = i
    return lookup


def audit(path, site, keys, markers, observed):
    """Verify every requested count, including implicit zeroes, in caller order."""
    keys, markers, observed = list(keys), tuple(markers), np.asarray(observed)
    if (len(set(keys)) != len(keys) or len(set(markers)) != len(markers)
            or observed.shape != (len(keys), len(markers)) or observed.dtype.kind not in 'ui'):
        raise ValueError('Repeated request or invalid count table')
    with h5py.File(path, 'r') as handle:
        group = handle['matrix']
        lookup = antibody_rows(group, site, markers)
        ids = group['barcodes'].asstr()[:]
        if ids.ndim != 1 or not len(ids) or any(cell.split() != [cell] or '\0' in cell for cell in ids):
            raise ValueError('Invalid barcode array')
        available = set(ids)
        if len(available) != len(ids) or not set(keys) <= available:
            raise ValueError('Missing or duplicate barcode')
        del available
        ptr, indices, values = (group[k] for k in ('indptr', 'indices', 'data'))
        shape = group['shape'][:]
        if (shape.dtype.kind not in 'ui' or shape.tolist() != [len(lookup), len(ids)]
                or ptr.shape != (len(ids)+1,) or ptr.dtype.kind not in 'ui'
                or indices.dtype.kind not in 'ui' or indices.ndim != 1
                or values.dtype.kind not in 'iuf' or values.shape != indices.shape):
            raise ValueError('Invalid Cell Ranger dimensions or storage types')
        offsets = ptr[:].astype(np.int64)
        if offsets[0] or offsets[-1] != len(indices) or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError('Invalid CSC column offsets')

        # Walk requested columns in file order. The within-cell row list may
        # be unsorted. Translate into output coordinates before reading values.
        requested = {key: i for i, key in enumerate(keys)}
        positions, destinations = [], []
        for column, cell in enumerate(ids):
            if cell not in requested:
                continue
            start, end = offsets[column:column+2]
            rows = indices[start:end].astype(np.int64)
            if np.any((rows < 0) | (rows >= len(lookup))):
                raise ValueError('Invalid CSC feature index')
            slots = lookup[rows]
            for offset in np.flatnonzero(slots >= 0):
                positions.append(start + offset)
                destinations.append(requested[cell]*len(markers) + slots[offset])
        if len(set(destinations)) != len(destinations):
            raise ValueError('Repeated antibody entry in a cell')
        expected = np.zeros(observed.shape, dtype=np.int32)
        # Small sorted point selections avoid reading any other expression value.
        for start in range(0, len(positions), 512):
            block = slice(start, start+512)
            counts = values[positions[block]]
            if not (np.all(counts >= 0) and np.all(counts <= np.iinfo(np.int32).max)
                    and np.array_equal(counts, counts.astype(np.int32))):
                raise ValueError('Non-integer or out-of-range count')
            expected.flat[destinations[block]] = counts
    if not np.array_equal(expected, observed):
        raise ValueError('Selected cell or antibody counts differ')
