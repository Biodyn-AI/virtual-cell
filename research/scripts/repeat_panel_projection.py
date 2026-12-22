"""Read only selected measurements from a 10x compressed sparse column matrix."""
import h5py
import numpy as np


def slots(size, keys):
    keys = np.asarray(keys)
    if (keys.ndim != 1 or not np.issubdtype(keys.dtype, np.integer)
            or len(keys) != len(np.unique(keys)) or np.any(keys < 0) or np.any(keys >= size)):
        raise ValueError('Invalid or repeated matrix index')
    indices = np.full(size, -1, dtype=np.int32)
    indices[keys] = np.arange(len(keys))
    return indices


def project(group, cells, markers):
    """Use HDF5 point selection. Only index vectors are read in full."""
    nmarkers, ncells = group['shape'][:]
    rows = slots(ncells, cells)
    columns = slots(nmarkers, markers)
    values = group['data']
    offsets, indices = group['indptr'][:], group['indices'][:]
    if (offsets.shape != (ncells+1,) or offsets[0] != 0 or np.any(np.diff(offsets) < 0)
            or offsets[-1] != len(indices) or len(indices) != len(values)
            or np.any(indices < 0) or np.any(indices >= nmarkers)):
        raise ValueError('Malformed compressed column input')
    row = np.repeat(rows, np.diff(offsets))
    column = columns[indices]
    positions = np.flatnonzero((row >= 0) & (column >= 0))
    counts = np.zeros((len(cells), len(markers)), dtype=np.int32)
    if len(positions):
        target = row[positions]*len(markers) + column[positions]
        if len(np.unique(target)) != len(positions):
            raise ValueError('Repeated sparse index')
        selected = np.empty(len(positions), dtype=values.dtype)
        space = values.id.get_space()
        space.select_elements(positions[:, None].astype(np.uint64))
        values.id.read(h5py.h5s.create_simple(selected.shape), space, selected)
        if not (np.isfinite(selected).all() and selected.min() >= 0
                and selected.max() <= np.iinfo(np.int32).max and np.equal(selected, np.rint(selected)).all()):
            raise ValueError('Expected raw nonnegative integer antibody counts')
        counts.flat[target] = selected
    return counts
