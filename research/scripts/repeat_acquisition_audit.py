"""Rebuild family 212 packet membership and verify permitted raw antibody counts."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts.repeat_acquisition_keys import inventory, markers
from scripts.repeat_matrix_projection import project


SITES = ('Chongqing', 'HCC')
MINIMUM = 15


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_design(root):
    receipt = json.loads((root/'design.json').read_bytes())
    manifest = root/'design.sha256'
    require(receipt == json.loads((root/'design_verified.json').read_bytes())
            and receipt['stage'] == 'design' and receipt['release'] == digest(manifest)
            and manifest.stat().st_size, 'Unverified design')
    for line in manifest.read_text().splitlines():
        expected, name = line.split('  ', 1)
        require(digest(root/name) == expected, 'Changed design archive')
        if name.startswith('design/'):
            require(digest(Path(name[7:])) == expected, 'Changed registered code')


def validate_packets(root, outcomes):
    """Validate both banks and the complete two-site inventory before opening any packet."""
    rosters = {}
    if outcomes:
        auth = json.loads((root/'authorized.json').read_bytes())
        require(set(auth['banks']) == set(SITES) and auth.get('verified') and auth.get('utc'),
                'Both verified releases required')
    for site in SITES:
        roster = json.loads((root/(site+'.json')).read_bytes())
        donors = roster['donors']
        require(roster['site'] == site and roster['eligible'] == len(donors) >= MINIMUM,
                'Unexpected site or participant total')
        for token, donor in donors.items():
            require(re.fullmatch(site+'-[a-f0-9]{16}', token)
                    and digest(root/'calibration'/(token+'.npz')) == donor['calibration_sha256'],
                    'Changed calibration')
        if outcomes:
            path = root/(site+'_bank.json')
            require(digest(path) == auth['banks'][site], 'Changed prediction bank')
            bank = json.loads(path.read_bytes())
            require(bank['nominee'] == 'antibody' and donors.keys() == bank['entries'].keys()
                    and all(re.fullmatch('[a-f0-9]{64}', value) for value in bank['entries'].values()),
                    'Incomplete or incorrect prediction bank')
        rosters[site] = roster
    expected = {key for site in SITES for key in rosters[site]['donors']}
    for folder in (['calibration', 'outcomes'] if outcomes else ['calibration']):
        require({p.stem for p in (root/folder).glob('*.npz') if p.is_file()} == expected,
                'Incomplete packet inventory')
    return rosters


def rectangle(path, shape, features, cells):
    """Request only source-ordered coordinates, then restore both axes independently."""
    rows = np.argsort(features)
    cols = np.argsort(cells)
    matrix = project(path, shape, np.asarray(features)[rows], np.asarray(cells)[cols])
    return matrix[np.ix_(np.argsort(cols), np.argsort(rows))]


def visible(sources, root, site, roster, samples):
    require(len(samples) == roster['initial'], 'Wrong initial participant count')
    pending = {}
    for gsm, sample in samples.items():
        person = sample['person']
        files = {k: sources/site/Path(url).name for k, url in sample['urls'].items()}
        height, positions = markers(files['features'], site)
        with gzip.open(files['barcodes'], 'rt') as stream:
            ids = [line.rstrip('\n') for line in stream]
        require(ids and all(code and not any(c.isspace() for c in code)
                for code in ids), 'Missing or malformed cell ID')
        frequencies = Counter(ids)
        unique = np.array([frequencies[code] == 1 for code in ids])
        shape = (height, len(ids))
        x = rectangle(files['matrix'], shape, positions[:20], range(len(ids)))
        positive = np.flatnonzero(x.any(axis=1) & unique)
        if len(positive) < 896:
            continue
        token = site + '-' + hashlib.sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        donor = roster['donors'].get(token)
        require(donor and token not in pending and donor['pool'] == gsm and donor['count'] == len(ids)
                and donor['eligible'] == len(positive)
                and donor.get('repeated_positions', 0) == int((~unique).sum())
                and donor['trial'] is (site == 'HCC' and person.startswith('B-')), 'Donor details disagree')
        prefix = f'surface-v1/{site}/{person}/{gsm}/'
        chosen = sorted(positive, key=lambda i: hashlib.sha256((prefix+ids[i]).encode()).digest())[:896]
        order = np.array([ids[i] for i in chosen])
        with np.load(root/'calibration'/(token+'.npz'), allow_pickle=False) as archive:
            require(sorted(archive.files) == ['ids', 'query', 'reference_ids', 'x', 'y']
                    and np.array_equal(archive['reference_ids'], order[:128])
                    and np.array_equal(archive['ids'], order[128:]), 'Cell selection differs')
            for key, rows in [('x', chosen[:128]), ('query', chosen[128:])]:
                values = archive[key]
                require(values.dtype == np.int32 and np.array_equal(values, x[rows]), 'Visible counts differ')
        pending[token] = files['matrix'], shape, positions[20:], chosen, order
    require(pending.keys() == roster['donors'].keys(), 'Wrong eligible participants')
    return pending


def compare_targets(root, selections, *, query):
    """Validate all IDs before projecting any target for this phase."""
    folder, portion, key = ('outcomes', slice(128, None), 'ids') if query else (
        'calibration', slice(128), 'reference_ids')
    requests = []
    for pending in selections.values():
        for token, (path, shape, features, cells, order) in pending.items():
            with np.load(root/folder/(token+'.npz'), allow_pickle=False) as archive:
                require((not query or sorted(archive.files) == ['ids', 'y'])
                        and np.array_equal(archive[key], order[portion]), 'Target IDs disagree')
                saved = archive['y']
                require(saved.dtype == np.int32 and saved.shape == (len(cells[portion]), 7),
                        'Invalid target array')
                requests.append((path, shape, features, cells[portion], saved))
    for path, shape, features, cells, saved in requests:
        require(np.array_equal(rectangle(path, shape, features, cells), saved), 'Target counts differ')


def verify(sources, root, *, outcomes=False):
    check_design(root)
    rosters = validate_packets(root, outcomes)
    entries = inventory(sources)
    selections = {}
    report = {}
    for site, roster in rosters.items():
        samples = {gsm: item for gsm, item in entries.items() if item['site'] == site}
        selections[site] = visible(sources, root, site, roster, samples)
        size = len(selections[site])
        trial = sum(item['trial'] for item in roster['donors'].values())
        report[site] = dict(participants=size, trial=trial, visible_values=size*896*20,
                            reference_values=size*128*7)
    compare_targets(root, selections, query=False)
    if outcomes:
        require(validate_packets(root, True) == rosters, 'Changed release')
        compare_targets(root, selections, query=True)
        for totals in report.values():
            cells = totals['participants']*768
            totals.update(query_cells=cells, query_values=cells*7)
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
        raise SystemExit(f'Acquisition verification failed ({type(error).__name__})') from None
