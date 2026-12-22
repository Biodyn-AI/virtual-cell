"""Audit both calibration rosters and optionally verify complete, released outcome packets."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.sparse import csc_matrix

from scripts.repeat_nih_visits import assignment_keys, linked
from scripts.repeat_xvir_keys import HDF5, identifier_rows


FILES = {'NIH': 39, 'Xvir': 49}
PARTICIPANTS = {'NIH': 17, 'Xvir': 24}
PANEL = {
    'NIH': ('CD3', 'CD20', 'CD25', 'CD27', 'CD45RO', 'CD69', 'CD57', 'CD127', 'TIGIT', 'CD226',
            'CD279', 'CD103', 'CD107a', 'CD155', 'CD275', 'CD154', 'CD278', 'CD196', 'CD185', 'CD1c',
            'CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA', 'HLA-DR'),
    'Xvir': HDF5,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def points(values, offsets):
    selected = np.empty(len(offsets), dtype=values.dtype)
    if len(offsets):
        space = values.id.get_space()
        space.select_elements(offsets[:, None].astype('u8'))
        values.id.read(h5py.h5s.create_simple(selected.shape), space, selected)
    return selected


def extract(group, cells, markers):
    """Slice a matrix of one-based addresses, with zero meaning no stored value."""
    shape = tuple(group['shape'][:])
    indptr, indices = group['indptr'][:], group['indices'][:]
    values = group['data']
    require(len(indices) == len(values) == indptr[-1] and len(indices) < 2**31 - 1, 'Invalid CSC length')
    addresses = csc_matrix((np.arange(1, len(indices)+1, dtype='i4'), indices, indptr), shape=shape)
    addresses.check_format(full_check=True)
    addresses.sort_indices()
    require(addresses.has_canonical_format, 'Duplicate sparse positions')
    for selected, size in ((cells, shape[1]), (markers, shape[0])):
        require(len(set(selected)) == len(selected) and all(0 <= i < size for i in selected),
                'Invalid or repeated selection')
    offsets = addresses[:, cells][markers, :].T.toarray()
    row, col = np.nonzero(offsets)
    locations = offsets[row, col] - 1
    raw_cells = np.asarray(cells, dtype=int)[row]
    # Check every address against the original column bounds and marker before any value read.
    require(np.all(indices[locations] == np.asarray(markers)[col])
            and np.all(indptr[raw_cells] <= locations) and np.all(locations < indptr[raw_cells+1]),
            'Address outside requested cells or markers')
    read = points(values, locations)
    require(np.all((read >= 0) & (read <= np.iinfo('i4').max) & (np.floor(read) == read)),
            'Unexpected calibration scale')
    offsets[row, col] = read
    return offsets


def metadata(root, site):
    lanes = defaultdict(dict)
    if site == 'NIH':
        keys, _ = assignment_keys(root/'metadata')
        first = {}
        for (batch, donor, _), visit in keys.items():
            first[donor] = min((visit, batch), first.get(donor, (visit, batch)))
        for cell, _ in linked(root):
            donor, visit, batch, lane, code = cell
            if first[donor] == (visit, batch):
                bucket = lanes[f'{batch}/{lane}/']
                require(code not in bucket, 'Repeated NIH assignment')
                bucket[code] = donor, visit, batch[1:]
    else:
        for library, donor, sample, pool, code in identifier_rows(root/'metadata/gse291286-cells.rds'):
            bucket = lanes[library]
            require(code.startswith(library+'_') and code not in bucket, 'Repeated or invalid XVIR assignment')
            bucket[code] = donor, sample, str(pool)
    return lanes


def lane_key(site, path):
    if site == 'NIH':
        match = re.fullmatch(r'GSM\d+_(B[123])_10xlane(\d+)_CSP_filtered_feature_bc_matrix\.h5', path.name)
        require(match, 'Unrecognized NIH filename')
        return f'{match[1]}/{int(match[2])}/'
    match = re.fullmatch(r'GSM\d+_XVIR1-POOL-SCC(\d+)\.h5', path.name)
    require(match, 'Unrecognized XVIR filename')
    return 'XVIR1-POOL-SCG' + match[1]


def layout(source, site):
    group = source['matrix' if site == 'NIH' else 'unknown']
    labels = group['features/id' if site == 'NIH' else 'gene_names'].asstr()[:].tolist()
    ids = group['barcodes'].asstr()[:]
    require(tuple(group['shape'][:]) == (len(labels), len(ids)) and len(set(ids)) == len(ids),
            'Invalid cell or feature inventory')
    require(all(labels.count(k) == 1 for k in PANEL[site]), 'Missing or duplicate panel label')
    markers = [labels.index(k) for k in PANEL[site]]
    if site == 'NIH':
        require(labels == group['features/name'].asstr()[:].tolist()
                and np.all(group['features/feature_type'].asstr()[:][markers] == 'Antibody Capture'),
                'Inconsistent NIH feature mapping')
    return group, ids, markers


def collect(root, site):
    inventory = json.loads((root/'public_antibodies.json').read_bytes())
    paths = sorted((root/'reserved'/site).glob('GSM*.h5'))
    records = {r['name']: r for r in inventory if r['site'] == site}
    require(len(paths) == FILES[site] and set(records) == {p.name for p in paths}, 'Missing source files')
    lanes = metadata(root, site)
    groups = defaultdict(list)
    for path in paths:
        require(sha(path) == records[path.name]['sha256'], 'Source checksum mismatch')
        lane = lane_key(site, path)
        bucket = lanes.pop(lane, {})
        with h5py.File(path) as source:
            group, ids, markers = layout(source, site)
            cells = [i for i, code in enumerate(ids) if code in bucket]
            require(len(cells) == len(bucket) and (site == 'NIH' or len(cells) == len(ids)),
                    'Unmatched assignment')
            if not cells:
                continue
            backbone = extract(group, cells, markers[:20])
            for i, row in zip(cells, backbone, strict=True):
                code = ids[i]
                groups[bucket[code]].append((lane + code if site == 'NIH' else code, row, path, i))
    require(not lanes, 'Unresolved assignment group')
    return groups


def pick(site, groups):
    """Visit samples in tie-break order. Replace a winner only on a strict size increase."""
    winners = {}
    for person, sample, pool in sorted(groups, key=lambda k: (k[0], k[1], int(k[2]))):
        rows = groups[person, sample, pool]
        valid = [item for item in rows if item[1].any()]
        if len(valid) < 896 or (person in winners and len(valid) <= winners[person][3]):
            continue
        prefix = '/'.join(('surface-v1', site, person, sample, pool, ''))
        valid.sort(key=lambda item: hash_text(prefix + item[0]))
        winners[person] = sample, pool, len(rows), len(valid), valid[:896]
    return winners


def confirm_inputs(root, output, site, *, outcomes=False):
    roster = json.loads((output/f'{site}.json').read_bytes())
    groups = collect(root, site)
    initial = len({key[0] for key in groups})
    chosen = pick(site, groups)
    donors = roster['donors']
    require(roster['site'] == site and initial == roster['initial'] and len(chosen) == len(donors)
            and roster['excluded'] == initial - len(chosen), 'Participant totals disagree')
    pending = {}
    for person, (sample, pool, total, eligible, rows) in chosen.items():
        stem = site + '-' + hash_text(site + '/' + person)[:16]
        require(stem in donors and stem not in pending, 'Participant roster mismatch')
        path = output/'calibration'/(stem+'.npz')
        checksum = sha(path)
        require(donors[stem] == dict(pool=pool, count=total, eligible=eligible,
                                     sample_sha256=hash_text(sample), calibration_sha256=checksum),
                'Specimen, pool, counts or checksum disagree')
        ids = [r[0] for r in rows]
        visible = np.stack([r[1] for r in rows])
        with np.load(path, allow_pickle=False) as archive:
            require(sorted(archive.files) == ['ids', 'query', 'reference_ids', 'x', 'y']
                    and len(set(ids)) == 896 and np.array_equal(archive['reference_ids'], ids[:128])
                    and np.array_equal(archive['ids'], ids[128:]), 'Cell selection or ordering disagrees')
            for field, counts in [('x', visible[:128]), ('query', visible[128:])]:
                values = archive[field]
                require(values.dtype == np.int32 and np.array_equal(values, counts), 'Visible panel mismatch')
        pending[stem] = path, checksum, rows if outcomes else rows[:128]
    require({p.stem for p in (output/'calibration').glob(site+'-*.npz')} == set(pending) and pending,
            'Unexpected or missing calibration file')
    return pending


def check_reference(site, pending):
    requests = defaultdict(list)
    for path, checksum, rows in pending.values():
        require(sha(path) == checksum, 'Calibration file changed')
        with np.load(path, allow_pickle=False) as archive:
            paired = archive['y']
        require(paired.shape == (128, 7) and paired.dtype == np.int32, 'Invalid reference panel')
        for (code, _, source, i), expected in zip(rows[:128], paired, strict=True):
            requests[source].append((i, code, expected))
    compare_points(site, requests)


def compare_points(site, requests):
    cells = values_read = total = 0
    for source, entries in requests.items():
        with h5py.File(source) as stream:
            group, ids, markers = layout(stream, site)
            prefix = lane_key(site, source) if site == 'NIH' else ''
            require(all(prefix + ids[i] == code for i, code, _ in entries), 'Requested barcode changed')
            values = extract(group, [i for i, _, _ in entries], markers[20:])
            require(np.array_equal(values, [x for _, _, x in entries]), 'Seven-marker counts disagree')
            cells += len(values)
            values_read += values.size
            total += int(values.sum(dtype=np.int64))
    return cells, values_read, total


def require_release(output):
    from scripts.repeat_panel_holdout import authorize
    authorize(output)
    expected = set()
    for site, count in PARTICIPANTS.items():
        donors = json.loads((output/f'{site}.json').read_bytes())['donors']
        require(len(donors) == count, 'Unexpected number of released participants')
        expected.update(output/'outcomes'/(stem+'.npz') for stem in donors)
    require(set((output/'outcomes').glob('*.npz')) == expected and all(p.is_file() for p in expected),
            'Incomplete or unexpected outcome inventory')


def query_requests(output, pending):
    """Use only the independently reconstructed query addresses, never packet-provided offsets."""
    requests = defaultdict(list)
    for stem, (_, _, rows) in pending.items():
        query = rows[128:]
        with np.load(output/'outcomes'/(stem+'.npz'), allow_pickle=False) as archive:
            require(sorted(archive.files) == ['ids', 'y'] and len(query) == 768
                    and np.array_equal(archive['ids'], [row[0] for row in query]), 'Outcome IDs disagree')
            saved = archive['y']
        require(saved.shape == (768, 7) and saved.dtype == np.int32 and saved.min() >= 0,
                'Unexpected outcome count layout')
        for (code, _, source, i), expected in zip(query, saved, strict=True):
            requests[source].append((i, code, expected))
    return requests


def verify(root, output, *, outcomes=False):
    if outcomes:
        require_release(output)
    # Both rosters must match in full before any seven-marker selection.
    confirmed = {site: confirm_inputs(root, output, site, outcomes=outcomes) for site in FILES}
    report = {}
    for site, pending in confirmed.items():
        check_reference(site, pending)
        n = len(pending)
        report[site] = dict(participants=n, visible_values=n*896*20, reference_values=n*128*7)
    if outcomes:
        # Check all released packet IDs at both sites before the first raw query read.
        released = {site: query_requests(output, pending) for site, pending in confirmed.items()}
        for site, requests in released.items():
            cells, values, total = compare_points(site, requests)
            require(cells == PARTICIPANTS[site]*768 and values == cells*7, 'Incomplete query projection')
            report[site].update(query_cells=cells, query_values=values, query_count_sum=total)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--outcomes', action='store_true', help='Also verify both released query sets')
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.sources, args.output, outcomes=args.outcomes), indent=2))
    except Exception as error:
        # A filename or array in an exception message could disclose an identifier.
        phase = 'Panel' if args.outcomes else 'Calibration'
        raise SystemExit(f'{phase} verification failed ({type(error).__name__})') from None
