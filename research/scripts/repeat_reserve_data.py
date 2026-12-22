"""Only read the chosen cells and antigens from the two reserved CSR archives."""
from collections import defaultdict
import hashlib
import re

import h5py
import numpy as np

from scripts.repeat_panel_projection import slots
from scripts.repeat_surface_data import input_order


def project(group, cells, markers, chunk=2048):
    """Gather sparse column addresses in bounded blocks. Read values via HDF5 point selection."""
    n,m = group.attrs['shape']
    selected = slots(n,cells)
    columns = slots(m,markers)
    ptr = group['indptr'][:]
    values, idx = group['data'],group['indices']
    if (len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=len(idx) or len(idx)!=len(values)
            or (ptr[1:]<ptr[:-1]).any()):
        raise ValueError('Malformed CSR counts')
    output = np.zeros((len(cells),len(markers)),dtype=np.int32)
    for start in range(0,n,chunk):
        stop = min(start+chunk,n)
        if selected[start:stop].max() < 0:
            continue
        indices = idx[ptr[start]:ptr[stop]]
        if (indices<0).any() or (indices>=m).any():
            raise ValueError('Invalid CSR column')
        pos = np.flatnonzero(columns[indices]>=0)
        absolute = pos+ptr[start]
        row = np.searchsorted(ptr[start+1:stop+1],absolute,side='right')+start
        take = selected[row]>=0
        if not take.any():
            continue
        dest = selected[row[take]]*len(markers)+columns[indices[pos[take]]]
        if len(np.unique(dest)) != len(dest):
            raise ValueError('Repeated sparse count')
        counts = np.empty(len(dest),dtype=values.dtype)
        space = values.id.get_space()
        space.select_elements(absolute[take,None].astype(np.uint64))
        values.id.read(h5py.h5s.create_simple(counts.shape),space,counts)
        if (not np.isfinite(counts).all() or counts.min()<0 or counts.max()>np.iinfo(np.int32).max
                or not np.array_equal(counts,np.rint(counts))):
            raise ValueError('Expected raw nonnegative tag counts')
        output.flat[dest] = counts
    return output


def select(site, rows, ids, visible):
    if site not in ('Newcastle','MGB') or len(ids)!=len(rows) or visible.shape!=(len(ids),20):
        raise ValueError('Unexpected receiving dataset')
    specimens = defaultdict(list)
    for i, key in enumerate(rows):
        specimens[key].append(i)
    eligible = visible.sum(1)>0
    chosen = {}
    for key in sorted(specimens):
        person,sample,channel = key
        n = int(eligible[specimens[key]].sum())
        if n>=896 and (person not in chosen or n>chosen[person][0]):
            chosen[person] = (n,sample,channel)
    selected = {}
    for person,(n,sample,channel) in chosen.items():
        name = f'{site}/{person}/{sample}/{channel}'
        digest = hashlib.sha256(('surface-v1/'+name).encode()).hexdigest()
        pool = re.sub('[ab]$','',channel) if site=='MGB' else sample
        if pool in selected and selected[pool]['priority']<digest:
            continue
        indices = np.array(specimens[person,sample,channel])
        order = input_order(name,ids[indices],visible[indices])
        token = hashlib.sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        selected[pool] = dict(key=f'{site}-{token}',pool=pool,priority=digest,eligible=n,
                              count=len(indices),indices=indices[order[:896]])
    result = {v['key']:v for v in selected.values()}
    if len(result)!=len(selected):
        raise ValueError('Participant token collision')
    return len(chosen),result
