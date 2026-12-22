"""Family 218. Project the signed Miami and Melbourne packets onto 16 references."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_reduced_score import NOMINEE, check_names
from scripts.repeat_short_packets import calibration, compare, design, signed, stage
from scripts.repeat_sparse_score import participants


SITES = ('Miami', 'Melbourne')
COUNTS = {'Miami': 18, 'Melbourne': 30}
RECEIPTS = ('parent_inputs', 'design', 'inputs', 'advance', 'timing', 'issued', 'parent_targets')


def rosters(folder, inputs, *other):
    records = {}
    for site in SITES:
        record = json.loads(signed(folder, site + '.json', inputs, *other).read_bytes())
        donors = record['donors']
        if len(donors) != COUNTS[site] or any(not re.fullmatch(site + '-[a-f0-9]{16}', k) for k in donors):
            raise ValueError('Unexpected participant roster')
        paths, _ = participants(folder, site, donors)
        for path in paths:
            name = 'calibration/' + path.name
            signed(folder, name, inputs, *other)
            if inputs[name] != donors[path.stem]['calibration_sha256']:
                raise ValueError('Calibration digest disagrees with roster')
        records[site] = record
    return records


def inventory(root, folder, keys):
    expected = {key + '.npz' for key in keys}
    if {p.name for p in (root / folder).glob('*.npz')} != expected:
        raise ValueError(f'Unexpected {folder} inventory')


def authorize(root):
    """Verify both complete issuances before opening any staged parent target."""
    design(root)
    auth = json.loads((root / 'authorized.json').read_bytes())
    if (set(auth['banks']) != set(SITES) or not auth.get('utc')
            or auth.get('verified') != [json.loads((root / f'{s}.json').read_bytes()) for s in RECEIPTS]):
        raise ValueError('Require both verified bank receipts and the pinned target release')
    issued = stage(root, 'issued')
    for name in ('inputs', 'advance', 'timing'):
        for suffix in ('json', 'sha256'):
            signed(root, f'{name}.{suffix}', issued)
    records = rosters(root, stage(root, 'inputs'), issued)
    tokens = {key for record in records.values() for key in record['donors']}
    for folder in ('calibration', 'final', 'standalone'):
        inventory(root, folder, tokens)
    for site, record in records.items():
        name = f'{site}_bank.json'
        bank = json.loads(signed(root, name, issued).read_bytes())
        check_names(bank['methods'])
        if issued[name] != auth['banks'][site] or bank['nominee'] != NOMINEE:
            raise ValueError('Changed forecast bank or nominee')
        for field in ('entries', 'cli'):
            if (bank[field].keys() != record['donors'].keys()
                    or not all(re.fullmatch('[a-f0-9]{64}', value) for value in bank[field].values())):
                raise ValueError('Incomplete bank or standalone predictions')
    for token in tokens:
        for folder in ('final', 'standalone'):
            signed(root, f'{folder}/{token}.npz', issued)
    return stage(root, 'parent_targets')


def packets(root, folder, pending, write):
    directory = root / folder
    if write:
        directory.mkdir(exist_ok=True)
    for key, packet in pending.items():
        path = directory / (key + '.npz')
        if path.is_symlink():
            raise ValueError('Unexpected packet link')
        if write and not path.exists():
            save(path, packet)
        else:
            compare(path, packet)
    inventory(root, folder, pending)


def project(parent, root, *, write):
    # Inspect only the signed input roster and calibration archives in family 214.
    frozen = stage(root, 'design')
    for suffix in ('json', 'sha256'):
        pinned = signed(root, 'parent_inputs.' + suffix, frozen)
        if pinned.read_bytes() != (parent / ('inputs.' + suffix)).read_bytes():
            raise ValueError('Different parent input release')
    records = rosters(parent, stage(parent, 'inputs'))
    pending = {key: calibration(parent / 'calibration' / (key + '.npz'))
               for record in records.values() for key in record['donors']}
    packets(root, 'calibration', pending, write)
    for site, record in records.items():
        for key, entry in record['donors'].items():
            entry['calibration_sha256'] = digest(root / 'calibration' / (key + '.npz'))
        path = root / (site + '.json')
        if write and not path.exists():
            path.write_text(json.dumps(record, indent=2) + '\n')
        if json.loads(path.read_bytes()) != record:
            raise ValueError('Changed participant selection or packet')
    return {key: packet['ids'] for key, packet in pending.items()}


def targets(root, queries, manifest):
    # The wrapper signs this copy after the parent score replay. No parent
    # outcomes, scores or model artifacts are consulted by this projection.
    inventory(root, 'parent_targets', queries)
    pending = {}
    for key, ids in queries.items():
        with np.load(signed(root, f'parent_targets/{key}.npz', manifest)) as source:
            if (sorted(source.files) != ['ids', 'y'] or source['ids'].dtype != ids.dtype
                    or not np.array_equal(source['ids'], ids)):
                raise ValueError('Changed query alignment')
            y = source['y']
            if y.shape != (768, 6) or y.dtype != np.int32 or y.min() < 0:
                raise ValueError('Invalid released counts')
            pending[key] = dict(ids=ids, y=y)
    return pending


def process(parent, root, *, outcomes, write):
    if outcomes:
        manifest = authorize(root)
    else:
        design(root)
        if write and ((root / 'authorized.json').exists() or (root / 'outcomes').exists()):
            raise ValueError('Already released')
    queries = project(parent, root, write=write and not outcomes)
    if outcomes:
        packets(root, 'outcomes', targets(root, queries, manifest), write)


def extract(parent, root, *, outcomes=False):
    process(parent, root, outcomes=outcomes, write=True)


def audit(parent, root, *, outcomes=False):
    process(parent, root, outcomes=outcomes, write=False)
    report = {}
    for site, n in COUNTS.items():
        report[site] = dict(participants=n, visible_values=n * 784 * 7, reference_values=n * 16 * 6)
        if outcomes:
            report[site].update(query_cells=n * 768, query_values=n * 768 * 6)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('--outcomes', action='store_true')
    args = cli.parse_args()
    extract(args.parent, args.root, outcomes=args.outcomes)
