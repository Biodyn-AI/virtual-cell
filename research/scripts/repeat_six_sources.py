"""Project specified cells and antibodies from Osaka or RAG Cell Ranger matrices."""
import h5py
import numpy as np

from scripts.repeat_panel_projection import slots


INPUTS = ('CD3', 'CD25', 'CD27', 'CD45RO', 'CD127', 'CD279')
TARGETS = ('CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA')
ALIASES = {'Osaka': {'CD279': 'PD-1', 'CD8': 'CD8a'}, 'RAG': {}}
BLOCK = 1 << 18


def _features(group, site):
    if site not in ALIASES:
        raise ValueError('Unknown assay site')
    names = group['features/name'].asstr()[:]
    kinds = group['features/feature_type'].asstr()[:]
    if names.ndim != 1 or names.shape != kinds.shape:
        raise ValueError('Malformed feature dictionary')
    antibody = kinds == 'Antibody Capture'
    rows = {}
    for key in INPUTS + TARGETS:
        found = np.flatnonzero(antibody & (names == ALIASES[site].get(key, key)))
        if len(found) != 1:
            raise ValueError(f'Missing or ambiguous {site} antibody {key}')
        rows[key] = int(found[0])
    return rows


def features(path, site):
    """Map all 12 canonical antibodies to their original zero-based rows."""
    with h5py.File(path, 'r') as handle:
        return _features(handle['matrix'], site)


def _keys(group):
    # Compact byte strings avoid building a Python dictionary of all droplets.
    raw = group['barcodes']
    if raw.ndim != 1 or h5py.check_string_dtype(raw.dtype) is None:
        raise ValueError('Invalid barcode array')
    keys = np.asarray(raw[:], dtype='S')
    order = np.argsort(keys)
    ordered = keys[order]
    if (not len(keys) or np.any(ordered[1:] == ordered[:-1])
            or any(not k or b'\0' in k or k.split() != [k] for k in keys)):
        raise ValueError('Invalid or duplicate cell barcode')
    return keys, order


def barcodes(path):
    """Return original full keys, including library suffixes, in matrix order."""
    with h5py.File(path, 'r') as handle:
        keys, _ = _keys(handle['matrix'])
        return [k.decode('utf-8') for k in keys]


def _positions(group, rows, columns):
    """Scan CSC row indices in blocks, retaining only requested positions."""
    indices, pointers, values = (group[k] for k in ('indices', 'indptr', 'data'))
    if (indices.ndim != 1 or indices.dtype.kind not in 'ui' or values.shape != indices.shape
            or values.dtype.kind not in 'iuf' or pointers.dtype.kind not in 'ui'
            or pointers.shape != (len(columns)+1,)):
        raise ValueError('Malformed CSC arrays')
    offsets = pointers[:].astype(np.int64)
    if offsets[0] != 0 or offsets[-1] != len(indices) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError('Malformed CSC offsets')
    for start in range(0, len(indices), BLOCK):
        source = indices[start:start+BLOCK]
        if source.min() < 0 or source.max() >= len(rows):
            raise ValueError('Invalid CSC feature index')
        marker = rows[source]
        hits = np.flatnonzero(marker >= 0)
        cell = columns[np.searchsorted(offsets, start + hits, side='right') - 1]
        selected = cell >= 0
        if selected.any():
            yield start + hits[selected], cell[selected], marker[hits[selected]]


def read_counts(path, barcodes, site, markers):
    """Return raw int32 counts in requested cell × canonical marker order."""
    with h5py.File(path, 'r') as handle:
        group = handle['matrix']
        mapping = _features(group, site)
        keys, order = _keys(group)
        shape = group['shape'][:]
        height = len(group['features/name'])
        if shape.dtype.kind not in 'ui' or shape.tolist() != [height, len(keys)]:
            raise ValueError('Matrix shape disagrees with feature or barcode list')
        cells, markers = list(barcodes), list(markers)
        if (any(not isinstance(k, str) or k not in mapping for k in markers)
                or any(not isinstance(k, str) or '\0' in k for k in cells)):
            raise ValueError('Invalid marker or cell request')
        requested = np.asarray([k.encode('utf-8') for k in cells], dtype='S')
        index = np.searchsorted(keys, requested, sorter=order)
        if np.any(index == len(keys)) or not np.array_equal(keys[order[index]], requested):
            raise ValueError('Missing cell barcode')
        columns = slots(len(keys), order[index])
        del keys, order
        rows = slots(height, np.array([mapping[k] for k in markers], dtype=int))
        counts = np.zeros((len(cells), len(markers)), dtype=np.int32)
        blocks = list(_positions(group, rows, columns))
        if not blocks:
            return counts
        positions, cell, marker = map(np.concatenate, zip(*blocks))
        target = cell.astype(np.int64) * len(markers) + marker
        if len(np.unique(target)) != len(target):
            raise ValueError('Repeated sparse coordinate')
        # Point selection keeps all other cells and markers out of the value buffer.
        values = group['data']
        space = values.id.get_space()
        space.select_elements(positions[:, None].astype(np.uint64))
        selected = np.empty(len(positions), dtype=values.dtype)
        values.id.read(h5py.h5s.create_simple(selected.shape), space, selected)
        if not (selected.min() >= 0 and selected.max().item() <= np.iinfo(np.int32).max
                and np.equal(selected, np.rint(selected)).all()):
            raise ValueError('Expected raw nonnegative int32 antibody counts')
        counts.flat[target] = selected
        return counts
