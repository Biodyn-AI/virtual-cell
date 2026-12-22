"""Reconstruct family 211 packet identities and counts from independent H5AD sparse addresses."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from scripts.repeat_reserve_keys import load_keys
from scripts.repeat_surface_data import marker_indices


FILES = {'Newcastle': 'haniffa.h5ad', 'MGB': 'GSE309086_acute_all_adt.h5ad'}
SHA = {'Newcastle': 'ec48f328f2e884c23376c8aa1f26041e11625762be5c30b0bd0869aa8bb1a334',
       'MGB': 'd68ff1a3071ce0c3d11634cdee248488d6fa8abb01407642cd56aaf636be18d7'}
FEATURES = '0e91f9d2c15947583cc29d075d47733de8c22eb05f1752889ae6c92fdef07042'
RAW = {'Newcastle': 'layers/raw', 'MGB': 'raw/X'}
NEWCASTLE = ('CD3 CD20 CD25 CD27 CD45RO CD69 B3GAT1 IL7R TIGIT CD226 PD1 ITGAE LAMP1 PVR '
             'ICOSLG CD40LG ICOS CCR6 CXCR5 CD1C CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR').split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def points(values, locations):
    """Issue a point selection, never an enclosing interval of measurement values."""
    selected = np.empty(len(locations), dtype=values.dtype)
    if len(locations):
        space = values.id.get_space()
        space.select_elements(locations[:, None].astype('u8'))
        values.id.read(h5py.h5s.create_simple(selected.shape), space, selected)
    return selected


def extract(raw, rows, columns, block=2048):
    """Use one-based addresses as synthetic CSR values. Zero means structurally absent."""
    n, m = raw.attrs['shape']
    ptr = raw['indptr'][:].astype('i8')
    features, values = raw['indices'], raw['data']
    require(len(ptr) == n+1 and ptr[0] == 0 and ptr[-1] == len(features) == len(values)
            and np.all(np.diff(ptr) >= 0), 'Invalid CSR pointers')
    rows, columns = np.asarray(rows, dtype=int), np.asarray(columns, dtype=int)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    require(len(rows) and 0 <= sorted_rows[0] <= sorted_rows[-1] < n
            and np.all(np.diff(sorted_rows) > 0) and len(set(columns)) == len(columns)
            and 0 <= columns.min() <= columns.max() < m, 'Invalid or repeated selection')
    counts = np.zeros((len(rows), len(columns)), dtype='i4')
    for first in range(0, n, block):
        last = min(first + block, n)
        i, j = np.searchsorted(sorted_rows, [first, last])
        if i == j:
            continue
        begin, end = ptr[first], ptr[last]
        indices = features[begin:end]
        require(end-begin < 2**31-1 and np.all((indices >= 0) & (indices < m)), 'Invalid CSR indices')
        addresses = csr_matrix((np.arange(1, end-begin+1, dtype='i4'), indices, ptr[first:last+1]-begin),
                               shape=(last-first, m))
        take = order[i:j]
        chosen = addresses[rows[take]-first][:, columns]
        chosen.sort_indices()
        require(chosen.has_canonical_format, 'Duplicate sparse address')
        offsets = chosen.toarray()
        r, c = np.nonzero(offsets)
        positions = offsets[r, c]-1
        locations = positions + begin
        cell = rows[take[r]]
        require(np.all(indices[positions] == columns[c]) and np.all(locations >= ptr[cell])
                and np.all(locations < ptr[cell+1]), 'Unrequested cell or marker')
        read = points(values, locations)
        require(np.all((read >= 0) & (read <= np.iinfo('i4').max) & (read == np.floor(read))),
                'Invalid raw antibody counts')
        counts[take[r], c] = read
    return counts


def labels(frame, key):
    """Decode only the selected legacy or current AnnData categorical column."""
    def strings(dataset):
        if h5py.check_string_dtype(dataset.dtype):
            return dataset.asstr()[:]
        # A missing numeric LPS time is a NaN, equivalent to the text label 'nan'.
        return dataset[:].astype(str)

    if isinstance(frame[key], h5py.Group):
        categories = strings(frame[key]['categories'])
        codes = frame[key]['codes'][:]
    elif '__categories/' + key in frame:
        categories = strings(frame['__categories/' + key])
        codes = frame[key][:]
    else:
        return strings(frame[key])
    require(codes.min() >= -1 and codes.max() < len(categories), 'Invalid categorical code')
    return np.append(categories, '')[codes]


def panel(sources, h, site):
    if site == 'Newcastle':
        names = h['var/_index'].asstr()[:]
        antibody = labels(h['var'], 'feature_types') == 'Antibody Capture'
        ids = np.where(antibody, names, '').tolist()
        expected = ['AB_' + name for name in NEWCASTLE]
    else:
        path = sources/'GSE309086_feature_reference_acute.csv.gz'
        require(digest(path) == FEATURES, 'Changed MGB feature reference')
        with gzip.open(path, 'rt') as stream:
            reference = list(csv.DictReader(stream))
        order = marker_indices([row['name'] for row in reference])
        expected = [reference[i]['id'].removeprefix('ADT_') for i in order]
        var = h['raw/var']
        ids = labels(var, 'id').tolist()
        keys = var[var.attrs['_index']].asstr()[:]
        require(len(set(ids)) == len(ids) == len(keys) and all(
            key.startswith(code+'-') for code, key in zip(ids, keys, strict=True) if code in expected),
            'Inconsistent raw feature keys')
    require(len(ids) == h[RAW[site]].attrs['shape'][1] and len(set(expected)) == 27
            and all(ids.count(code) == 1 for code in expected), 'Unresolved marker alignment')
    return [ids.index(code) for code in expected]


def cohort(sources, obs, site):
    if site == 'Newcastle':
        keys = load_keys(sources/'newcastle_keys.json')
        keep = (labels(obs, 'Site') == 'Ncl') & (labels(obs, 'Resample') == 'Initial')
        keep &= np.isin(labels(obs, 'time_after_LPS'), ['', 'nan'])
        rows = np.flatnonzero(keep)
        sample = labels(obs, 'sample_id')[rows]
        require(set(sample) == set(keys), 'Unmatched Newcastle sample')
        groups = ((keys[s], s, s) for s in sample)
    else:
        keep = obs['has_adt'][:]
        require(keep.dtype == np.bool_, 'Invalid ADT flag')
        keep &= (labels(obs, 'time_point') == 'D0') & (labels(obs, 'adt_status') == 'measured')
        rows = np.flatnonzero(keep)
        groups = zip(*(labels(obs, k)[rows] for k in ('donor', 'sample_id', 'batch')), strict=True)
    index = obs[obs.attrs['_index']]
    require(len(index) == len(keep) and len(rows), 'Empty or misaligned sample frame')
    ids = np.empty(len(rows), dtype=object)
    for first in range(0, len(index), 100_000):
        last = min(first+100_000, len(index))
        i, j = np.searchsorted(rows, [first, last])
        if j > i:
            ids[i:j] = index.asstr()[first:last][rows[i:j]-first]
    require(len(set(ids)) == len(ids), 'Repeated cell identifier')
    return rows, groups, ids


def select(site, groups, ids, visible):
    candidates = defaultdict(list)
    for i, (group, positive) in enumerate(zip(groups, visible, strict=True)):
        if positive:
            candidates[group].append(i)
    best = {}
    for (person, sample, channel), rows in candidates.items():
        require(all((person, sample, channel)), 'Incomplete specimen key')
        if len(rows) >= 896:
            rank = (-len(rows), sample, channel)
            if person not in best or rank < best[person]:
                best[person] = rank
    pools = {}
    for person, (_, sample, channel) in best.items():
        pool = channel
        if site == 'MGB':
            match = re.fullmatch(r'(batch[0-9]+)[ab]?', channel)
            require(match, 'Unrecognized MGB channel')
            pool = match[1]
        prefix = f'surface-v1/{site}/{person}/{sample}/{channel}'
        pools.setdefault(pool, []).append((sha(prefix), prefix, person, sample, channel))
    selected = {}
    for pool, choices in pools.items():
        _, prefix, person, sample, channel = min(choices)
        rows = candidates[person, sample, channel]
        stem = site + '-' + sha(site + '/' + person)[:16]
        require(stem not in selected, 'Duplicate identity')
        rows.sort(key=lambda i: sha(prefix + '/' + ids[i]))
        selected[stem] = pool, len(rows), rows[:896]
    return selected


def inventory(root, outcomes):
    rosters = {}
    if outcomes:
        banks = json.loads((root/'authorized.json').read_bytes())['banks']
        require(set(banks) == set(FILES), 'Both releases required')
    for site in FILES:
        roster = json.loads((root/f'{site}.json').read_bytes())
        donors = roster['donors']
        require(roster['site'] == site and donors and all(re.fullmatch(site+'-[a-f0-9]{16}', key)
                for key in donors), 'Unexpected participant roster')
        if outcomes:
            receipt = root/f'{site}_bank.json'
            require(digest(receipt) == banks[site], 'Changed bank')
            entries = json.loads(receipt.read_bytes())['entries']
            require(set(entries) == set(donors) and all(re.fullmatch('[a-f0-9]{64}', value)
                    for value in entries.values()), 'Incomplete bank')
        rosters[site] = donors
    tokens = {stem for donors in rosters.values() for stem in donors}
    for folder in (['calibration', 'outcomes'] if outcomes else ['calibration']):
        require(tokens == {p.stem for p in (root/folder).glob('*.npz') if p.is_file()},
                'Incomplete packet inventory')
    for donors in rosters.values():
        for stem, record in donors.items():
            require(digest(root/'calibration'/(stem+'.npz')) == record['calibration_sha256'],
                    'Calibration digest mismatch')
    return rosters


def confirm_visible(sources, root, site, donors):
    path = sources/FILES[site]
    require(digest(path) == SHA[site], 'Unexpected archive')
    with h5py.File(path) as h:
        columns = panel(sources, h, site)
        obs = h['obs']
        require(len(obs[obs.attrs['_index']]) == h[RAW[site]].attrs['shape'][0], 'Misaligned cell index')
        rows, groups, ids = cohort(sources, obs, site)
        x = extract(h[RAW[site]], rows, columns[:20])
    picked = select(site, groups, ids, x.any(axis=1))
    require(picked.keys() == donors.keys(), 'Different selected participants')
    pending = {}
    for stem, (pool, eligible, chosen) in picked.items():
        record = donors[stem]
        require(pool == record['pool'] and eligible == record['eligible'], 'Group or eligibility mismatch')
        with np.load(root/'calibration'/(stem+'.npz'), allow_pickle=False) as packet:
            require(sorted(packet.files) == ['ids', 'query', 'reference_ids', 'x', 'y']
                    and np.array_equal(packet['reference_ids'], ids[chosen[:128]])
                    and np.array_equal(packet['ids'], ids[chosen[128:]]), 'Cell selection mismatch')
            for key, subset in [('x', chosen[:128]), ('query', chosen[128:])]:
                saved = packet[key]
                require(saved.dtype == np.int32 and np.array_equal(saved, x[subset]), 'Visible mismatch')
        pending[stem] = rows[chosen], ids[chosen]
    return pending


def confirm_targets(sources, root, site, pending, *, query):
    folder, portion, key = ('outcomes', slice(128, None), 'ids') if query else (
        'calibration', slice(128), 'reference_ids')
    rows, expected = [], []
    for stem, (indices, ids) in pending.items():
        with np.load(root/folder/(stem+'.npz'), allow_pickle=False) as packet:
            require((not query or sorted(packet.files) == ['ids', 'y'])
                    and np.array_equal(packet[key], ids[portion]), 'Target IDs disagree')
            y = packet['y']
            require(y.shape == (len(indices[portion]), 7) and y.dtype == np.int32, 'Wrong target shape')
            rows.extend(indices[portion])
            expected.append(y)
    with h5py.File(sources/FILES[site]) as h:
        observed = extract(h[RAW[site]], rows, panel(sources, h, site)[20:])
    require(np.array_equal(observed, np.vstack(expected)), 'Target mismatch')
    return observed.size


def verify(sources, root, *, outcomes=False):
    rosters = inventory(root, outcomes)
    # Neither a packet nor an external roster gets to choose raw target addresses.
    pending = {site: confirm_visible(sources, root, site, donors) for site, donors in rosters.items()}
    report = {}
    for site, selected in pending.items():
        size = confirm_targets(sources, root, site, selected, query=False)
        report[site] = dict(participants=len(selected), visible_values=896*20*len(selected),
                            reference_values=size)
    if outcomes:
        require(inventory(root, True) == rosters, 'Changed release')
        for site, selected in pending.items():
            size = confirm_targets(sources, root, site, selected, query=True)
            report[site].update(query_cells=768*len(selected), query_values=size)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--outcomes', action='store_true', help='Require both releases and check query targets')
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.sources, args.root, outcomes=args.outcomes), indent=2))
    except Exception as error:
        # Avoid disclosing identifiers from file names or metadata in logs.
        raise SystemExit(f'Packet verification failed ({type(error).__name__})') from None
