"""Combine 16 personal references with 56 cells from each of two same-site helpers."""
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from numpy.lib import format

from scripts.repeat_short_packets import REFERENCE, signed, stage
from scripts.repeat_sparse_score import participants


def select(site, tokens):
    """Select two helpers by token hash, leaving at least 15 distinct recipients."""
    keys = list(tokens)
    if len(keys) < 17 or len(set(keys)) != len(keys):
        raise ValueError('Require at least 17 unique participants')
    helpers = sorted(keys, key=lambda key: sha256(f'bridge-v1/{site}/{key}'.encode()).digest())[:2]
    return helpers, sorted(set(keys) - set(helpers))


def validate(packet, n):
    shapes = dict(x=(n, 7), y=(n, 6), reference_ids=(n,))
    if n == 16:
        shapes.update(query=(768, 7), ids=(768,))
    if packet.keys() != shapes.keys():
        raise ValueError('Unexpected packet fields')
    identifiers = set()
    for key, shape in shapes.items():
        values = packet[key]
        if values.shape != shape:
            raise ValueError('Incorrect packet dimensions')
        if key in ('reference_ids', 'ids'):
            if values.dtype.kind != 'U' or np.any(np.char.strip(values) == ''):
                raise ValueError('Invalid cell identifier')
            identifiers.update(values)
        elif (values.dtype.kind not in 'ui' or values.min() < 0
              or key != 'y' and not values.any(axis=1).all()):
            raise ValueError('Require raw counts and positive visible totals')
    if len(identifiers) != n + (768 if n == 16 else 0):
        raise ValueError('Repeated cells or overlap with the query')


def assemble(sample, helpers):
    """Keep personal IDs and query order. Raw helper barcodes can recur across people."""
    if len(helpers) != 2:
        raise ValueError('Expected two helper panels')
    validate(sample, 16)
    for helper in helpers:
        validate(helper, 56)
    refs = np.asarray([*sample['reference_ids'],
                       *(f'helper{i}/{key}' for i, h in enumerate(helpers) for key in h['reference_ids'])])
    if len(set(refs) | set(sample['ids'])) != 896:
        raise ValueError('Helper ID collides with a recipient cell')
    counts = {k: np.concatenate([p[k] for p in (sample, *helpers)]) for k in ('x', 'y')}
    return dict(**counts, reference_ids=refs, ids=sample['ids'], query=sample['query'])


def helper_prefix(path):
    """Hash checks cover the whole archive upstream. Decode only 56 reference rows."""
    packet = {}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != ['ids.npy', 'query.npy', 'reference_ids.npy', 'x.npy', 'y.npy']:
            raise ValueError('Unexpected helper archive')
        for key, expected in REFERENCE.items():
            with archive.open(key + '.npy') as stream:
                version = format.read_magic(stream)
                reader = {(1, 0): format.read_array_header_1_0, (2, 0): format.read_array_header_2_0}.get(version)
                if reader is None:
                    raise ValueError('Unexpected helper header')
                shape, fortran, dtype = reader(stream)
                if (shape != expected or fortran
                        or (dtype.kind != 'U' if key == 'reference_ids' else dtype != np.int32)):
                    raise ValueError('Require C-order reference arrays')
                rows = (56, *shape[1:])
                raw = stream.read(int(np.prod(rows)) * dtype.itemsize)
                packet[key] = np.frombuffer(raw, dtype=dtype).reshape(rows)
    return packet


def metadata(folder, name, nominee):
    """Check receipt identities, manifests and bank membership without loading any scores."""
    receipts = json.loads(Path(f'results/repeat_{name}_recovery.json').read_bytes())['stages']
    manifests = {}
    for label in ('inputs', 'issued', 'scored'):
        if json.loads((folder/(label+'.json')).read_bytes()) != receipts[label]:
            raise ValueError('Different historical release')
        manifests[label] = stage(folder, label)
    auth = json.loads(signed(folder, 'authorized.json', manifests['scored']).read_bytes())
    inputs, issued = manifests['inputs'], manifests['issued']
    rosters = {}
    for site, n in (('Stanford', 19), ('Berlin', 17)):
        path = signed(folder, site+'.json', inputs, issued)
        roster = json.loads(path.read_bytes())
        donors = roster['donors']
        if len(donors) != n or any(not re.fullmatch(site+'-[a-f0-9]{16}', k) for k in donors):
            raise ValueError('Unexpected participants')
        participants(folder, site, donors)
        bank_name = site+'_bank.json'
        bank = json.loads(signed(folder, bank_name, issued).read_bytes())
        if (issued[bank_name] != auth['banks'][site] or bank['nominee'] != nominee
                or any(bank[k].keys() != donors.keys() for k in ('entries', 'cli'))):
            raise ValueError('Different participant bank')
        for key, entry in donors.items():
            filename = 'calibration/'+key+'.npz'
            if not inputs[filename] == issued[filename] == entry['calibration_sha256']:
                raise ValueError('Unmatched calibration digest')
        # All other metadata must be identical across the two reference budgets.
        for entry in donors.values():
            del entry['calibration_sha256']
        rosters[site] = roster
    return receipts, rosters, inputs


def released(archive, short):
    """Read only family 213 helper prefixes and the other participants' 215 packets."""
    full, original, older = metadata(archive, 'sparse', 'sparse')
    subset, reduced, newer = metadata(short, 'short', 'reliability')
    if subset['parent_inputs'] != full['inputs'] or original != reduced:
        raise ValueError('Mismatched parent release or participant roster')
    for site, roster in original.items():
        helpers, recipients = select(site, roster['donors'])
        references = [helper_prefix(signed(archive, f'calibration/{k}.npz', older)) for k in helpers]
        for key in recipients:
            source = signed(short, f'calibration/{key}.npz', newer)
            with np.load(source, allow_pickle=False) as packet:
                sample = dict(packet)
            yield site, key, helpers.copy(), assemble(sample, references)
