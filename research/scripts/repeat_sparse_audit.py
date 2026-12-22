"""Verify the registered Stanford and Berlin seven-input, six-target antibody packets."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts.repeat_acquisition_audit import check_design, digest, require
from scripts.repeat_matrix_projection import project
from scripts.repeat_sparse_keys import SITES, berlin_ids, inventory, markers

MINIMUM = 15


def packets(root, outcomes):
    """Verify all packet digests and both releases before opening a single NPZ."""
    rosters = {}
    if outcomes:
        auth = json.loads((root / 'authorized.json').read_bytes())
        require(
            set(auth['banks']) == set(SITES) and auth.get('verified') and auth.get('utc'),
            'Both bank approvals required',
        )
    for site in SITES:
        roster = json.loads((root / f'{site}.json').read_bytes())
        donors = roster['donors']
        require(
            roster['site'] == site and roster['eligible'] == len(donors) >= MINIMUM,
            'Incorrect site or eligible count',
        )
        for token, donor in donors.items():
            require(
                re.fullmatch(site + '-[a-f0-9]{16}', token)
                and digest(root / 'calibration' / (token + '.npz')) == donor['calibration_sha256'],
                'Calibration digest mismatch',
            )
        if outcomes:
            path = root / f'{site}_bank.json'
            require(digest(path) == auth['banks'][site], 'Changed forecast bank')
            bank = json.loads(path.read_bytes())
            require(bank['nominee'] == 'sparse', 'Wrong nominee')
            for name in ('entries', 'cli'):
                require(
                    bank[name].keys() == donors.keys()
                    and all(re.fullmatch('[a-f0-9]{64}', code) for code in bank[name].values()),
                    'Incomplete forecast bank',
                )
        rosters[site] = roster
    expected = {key for site in SITES for key in rosters[site]['donors']}
    for folder in (['calibration', 'outcomes'] if outcomes else ['calibration']):
        require(
            {p.stem for p in (root / folder).glob('*.npz') if p.is_file()} == expected,
            'Incomplete packet inventory',
        )
    return rosters


def source_files(sources, root, entries):
    manifest = sources / 'matrix.json'
    require(
        digest(manifest) == (root / 'matrix.sha256').read_text().split()[0], 'Source manifest changed'
    )
    hashes = json.loads(manifest.read_bytes())
    paths = {
        key: {k: sources / entry['site'] / Path(url).name for k, url in entry['urls'].items()}
        for key, entry in entries.items()
    }
    files = [path for group in paths.values() for path in group.values()]
    require(
        len(files) == len(set(files)) == len(hashes)
        and all(digest(path) == hashes.get(str(path.relative_to(sources))) for path in files),
        'Unexpected or changed source files',
    )
    return paths


def berlin_rectangle(group, shape, features, cells, block=1_000_000):
    """Locate requested CSC positions by pointer search in bounded index blocks."""
    starts = group['indptr'][:].astype('i8')
    indices, values = group['indices'], group['data']
    require(
        tuple(group['shape'][:]) == shape
        and len(starts) == shape[1] + 1
        and starts[0] == 0
        and np.all(np.diff(starts) >= 0)
        and starts[-1] == len(indices) == len(values),
        'Malformed CSC matrix',
    )
    marker = np.full(shape[0], -1, dtype='i4')
    row = np.full(shape[1], -1, dtype='i4')
    marker[features] = np.arange(len(features))
    row[cells] = np.arange(len(cells))
    counts = np.full((len(cells), len(features)), -1, dtype='i4')
    for start in range(0, len(indices), block):
        codes = indices[start : start + block]
        require(np.all((codes >= 0) & (codes < shape[0])), 'Invalid sparse row')
        possible = np.flatnonzero(marker[codes] >= 0)
        local = row[np.searchsorted(starts[1:], start + possible, side='right')]
        use = local >= 0
        if not use.any():
            continue
        offset = possible[use]
        destination = local[use] * len(features) + marker[codes[offset]]
        require(
            len(np.unique(destination)) == len(offset) and np.all(counts.flat[destination] == -1),
            'Repeated sparse coordinate',
        )
        # Sorting by stored offset makes the HDF5 point request independent of packet order.
        selected = np.empty(len(offset), dtype=values.dtype)
        space = values.id.get_space()
        space.select_elements((start + offset[:, None]).astype('u8'))
        values.id.read(h5py.h5s.create_simple(selected.shape), space, selected)
        require(
            np.all((selected >= 0) & (selected <= np.iinfo('i4').max) & (np.floor(selected) == selected)),
            'Invalid raw counts',
        )
        counts.flat[destination] = selected
    counts[counts < 0] = 0
    return counts


def rectangle(files, shape, features, cells):
    if 'h5' in files:
        with h5py.File(files['h5'], 'r') as stream:
            return berlin_rectangle(stream['matrix'], shape, features, cells)
    order, columns = np.argsort(cells), np.argsort(features)
    table = project(files['matrix'], shape, np.asarray(features)[columns], np.asarray(cells)[order])
    return table[np.ix_(np.argsort(order), np.argsort(columns))]


def select(files, site, prefix, allowed):
    if site == 'Berlin':
        with h5py.File(files['h5'], 'r') as stream:
            ids = stream['matrix/barcodes'].asstr()[:].tolist()
        require(allowed and allowed.issubset(ids), 'Incomplete V1 PBMC identifiers')
        height, features = markers(files['h5'], site)
    else:
        with gzip.open(files['barcodes'], 'rt') as stream:
            ids = stream.read().splitlines()
        height, features = markers(files['features'], site)
    require(
        len(set(features)) == len(features) == 13 and min(features) >= 0 and max(features) < height,
        'Invalid marker panel',
    )
    require(ids and all(code and not any(c.isspace() for c in code) for code in ids), 'Invalid barcode')
    counts = Counter(ids)
    cells = [
        i for i, code in enumerate(ids) if counts[code] == 1 and (allowed is None or code in allowed)
    ]
    if len(cells) < 896:
        return None
    shape = height, len(ids)
    visible = rectangle(files, shape, features[:7], cells)
    valid = np.flatnonzero(visible.any(axis=1))
    if len(valid) < 896:
        return None
    order = sorted(valid, key=lambda j: hashlib.sha256((prefix + ids[cells[j]]).encode()).digest())[:896]
    chosen = [cells[j] for j in order]
    repeated = sum(n for n in counts.values() if n > 1)
    return shape, features[7:], chosen, [ids[i] for i in chosen], visible[order], len(valid), repeated


def confirm_visible(root, site, roster, samples, files, masks):
    require(roster['initial'] == len({s['person'] for s in samples.values()}), 'Wrong participant count')
    pending = {}
    for key in sorted(samples, key=lambda k: (samples[k]['rank'], k)):
        person, batch = samples[key]['person'], samples[key]['batch']
        token = site + '-' + hashlib.sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        if token in pending:
            continue
        prefix = f'surface-v1/{site}/{person}/{key}/'
        selected = select(files[key], site, prefix, masks[key] if site == 'Berlin' else None)
        if selected is None:
            continue
        shape, targets, chosen, ids, x, eligible, repeated = selected
        donor = roster['donors'].get(token)
        require(
            donor
            and donor['source_key'] == key
            and donor['pool'] == donor['batch'] == batch
            and donor['count'] == shape[1]
            and donor['eligible'] == eligible
            and donor['repeated_positions'] == repeated,
            'Visit, batch or cell counts disagree',
        )
        with np.load(root / 'calibration' / (token + '.npz'), allow_pickle=False) as archive:
            require(
                sorted(archive.files) == ['ids', 'query', 'reference_ids', 'x', 'y']
                and np.array_equal(archive['reference_ids'], ids[:128])
                and np.array_equal(archive['ids'], ids[128:]),
                'Cell selection differs',
            )
            for name, values in [('x', x[:128]), ('query', x[128:])]:
                saved = archive[name]
                require(
                    saved.dtype == np.int32 and np.array_equal(saved, values), 'Input measurements differ'
                )
        pending[token] = files[key], shape, targets, chosen, ids
    require(pending.keys() == roster['donors'].keys(), 'Different participant set')
    return pending


def confirm_targets(root, selections, *, query):
    """Validate all packet IDs before reading any target in this phase."""
    folder, portion, key = (
        ('outcomes', slice(128, None), 'ids') if query else ('calibration', slice(128), 'reference_ids')
    )
    requests = []
    for pending in selections.values():
        for token, (files, shape, targets, chosen, ids) in pending.items():
            with np.load(root / folder / (token + '.npz'), allow_pickle=False) as archive:
                require(
                    (not query or sorted(archive.files) == ['ids', 'y'])
                    and np.array_equal(archive[key], ids[portion]),
                    'Wrong target IDs',
                )
                y = archive['y']
                require(y.dtype == np.int32 and y.shape == (len(ids[portion]), 6), 'Invalid target array')
                requests.append((files, shape, targets, chosen[portion], y))
    for files, shape, targets, cells, y in requests:
        require(np.array_equal(rectangle(files, shape, targets, cells), y), 'Target counts differ')


def verify(sources, root, *, outcomes=False):
    check_design(root)
    rosters = packets(root, outcomes)
    entries = inventory(sources)
    files = source_files(sources, root, entries)
    masks = berlin_ids(sources)
    require(
        set(masks) == {k for k, s in entries.items() if s['site'] == 'Berlin'}, 'Different Berlin set'
    )
    selections, report = {}, {}
    for site in SITES:
        samples = {k: s for k, s in entries.items() if s['site'] == site}
        selections[site] = confirm_visible(root, site, rosters[site], samples, files, masks)
        n = len(selections[site])
        report[site] = dict(participants=n, visible_values=n * 896 * 7, reference_values=n * 128 * 6)
    confirm_targets(root, selections, query=False)
    if outcomes:
        require(packets(root, True) == rosters, 'Changed release')
        confirm_targets(root, selections, query=True)
        for stats in report.values():
            cells = stats['participants'] * 768
            stats.update(query_cells=cells, query_values=cells * 6)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--outcomes', action='store_true', help='Also verify both released query sets')
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.sources, args.root, outcomes=args.outcomes), indent=2))
    except Exception as error:
        # Do not log filenames or cell identifiers on failure.
        raise SystemExit(f'Sparse panel verification failed ({type(error).__name__})') from None
