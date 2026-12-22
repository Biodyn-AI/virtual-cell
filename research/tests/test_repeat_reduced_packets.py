"""Synthetic family 214 receipts, paired counts and a separate target release."""
import json

import numpy as np
import pytest

from scripts import repeat_reduced_packets as packets
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_issue import METHODS


COUNTS = {'Miami': 18, 'Melbourne': 30}


def seal(root, name, files):
    manifest = root / f'{name}.sha256'
    manifest.write_text(''.join(f'{digest(root / key)}  {key}\n' for key in files))
    receipt = json.dumps(dict(stage=name, release=digest(manifest)))
    (root / f'{name}.json').write_text(receipt)
    if name == 'design':
        (root / 'design_verified.json').write_text(receipt)


def files(root, directory):
    return [str(path.relative_to(root)) for path in sorted((root / directory).glob('*.npz'))]


def inputs(root):
    return [site + '.json' for site in COUNTS] + files(root, 'calibration')


def pin(parent, root):
    seal(parent, 'inputs', inputs(parent))
    for suffix in ('json', 'sha256'):
        (root / f'parent_inputs.{suffix}').write_bytes((parent / f'inputs.{suffix}').read_bytes())
    seal(root, 'design', ['parent_inputs.json', 'parent_inputs.sha256'])


@pytest.fixture
def study(tmp_path):
    parent, root = tmp_path / '214', tmp_path / '218'
    root.mkdir()
    (parent / 'calibration').mkdir(parents=True)
    ids = np.array([f'cell-{i}' for i in range(896)])
    for site, count in COUNTS.items():
        donors = {}
        for i in range(count):
            token = f'{site}-{i:016x}'
            path = parent / 'calibration' / (token + '.npz')
            x = np.arange(896 * 7, dtype='i4').reshape(896, 7) + i
            y = np.arange(128 * 6, dtype='i4').reshape(128, 6) + i
            # Invalid values in the unused 112 rows must never enter calibration.
            x[16:128] = y[16:] = -1
            np.savez(path, x=x[:128], y=y, reference_ids=ids[:128], query=x[128:], ids=ids[128:])
            donors[token] = dict(source_key=token, batch=str(i % 3), pool=str(i % 3),
                                 count=896, eligible=896, calibration_sha256=digest(path))
        roster = dict(site=site, initial=count, eligible=count, donors=donors)
        (parent / (site + '.json')).write_text(json.dumps(roster))
    pin(parent, root)
    return parent, root


def issue(root, bad=None):
    seal(root, 'inputs', inputs(root))
    seal(root, 'advance', ['inputs.json'])
    seal(root, 'timing', ['advance.json'])
    issued = inputs(root)
    for folder in ('standalone', 'final'):
        (root / folder).mkdir()
        for source in (root / 'calibration').glob('*.npz'):
            (root / folder / source.name).write_bytes(b'forecast')
        issued.extend(files(root, folder))
    banks = {}
    for site in COUNTS:
        donors = json.loads((root / (site + '.json')).read_text())['donors']
        methods = [*METHODS, 'fixed16', 'marker16', 'sparsity16', 'adaptive16']
        bank = dict(methods=methods, nominee='adaptive16',
                    entries={k: 'a' * 64 for k in donors}, cli={k: 'b' * 64 for k in donors})
        if site == 'Melbourne':
            if bad == 'cli':
                bank['cli'].pop(next(iter(donors)))
            if bad == 'method':
                bank['methods'][43] = 'unexpected'
            if bad == 'nominee':
                bank['nominee'] = 'reliability'
        path = root / f'{site}_bank.json'
        path.write_text(json.dumps(bank))
        banks[site] = digest(path)
        issued.append(path.name)
    issued.extend(f'{name}.{suffix}' for name in ('inputs', 'advance', 'timing') for suffix in ('json', 'sha256'))
    seal(root, 'issued', issued)
    (root / 'parent_targets').mkdir()
    for path in (root / 'calibration').glob('*.npz'):
        with np.load(path) as sample:
            ids = sample['ids']
        if bad == 'alignment' and path.name.startswith('Melbourne'):
            ids = ids[::-1]
        np.savez(root / 'parent_targets' / path.name, ids=ids, y=np.full((768, 6), 7, dtype='i4'))
    seal(root, 'parent_targets', files(root, 'parent_targets'))
    stages = ('parent_inputs', 'design', 'inputs', 'advance', 'timing', 'issued', 'parent_targets')
    verified = [json.loads((root / f'{name}.json').read_text()) for name in stages]
    if bad == 'receipt':
        verified[-1]['release'] = 'f' * 64
    if bad == 'bank':
        banks.pop('Melbourne')
    (root / 'authorized.json').write_text(json.dumps(dict(banks=banks, utc='test', verified=verified)))


def test_subset_and_separate_target_release(study):
    parent, root = study
    packets.extract(parent, root)
    packets.extract(parent, root)
    expected = {site: dict(participants=n, visible_values=n * 784 * 7, reference_values=n * 16 * 6)
                for site, n in COUNTS.items()}
    assert packets.audit(parent, root) == expected
    assert not (root / 'outcomes').exists()
    for path in (root / 'calibration').glob('*.npz'):
        with np.load(path) as new, np.load(parent / 'calibration' / path.name) as old:
            assert sorted(new.files) == sorted(old.files)
            for key in old.files:
                values = old[key] if key in ('ids', 'query') else old[key][:16]
                np.testing.assert_array_equal(new[key], values, strict=True)
    issue(root)
    packets.extract(parent, root, outcomes=True)
    for site, n in COUNTS.items():
        expected[site].update(query_cells=n * 768, query_values=n * 768 * 6)
    assert packets.audit(parent, root, outcomes=True) == expected
    with pytest.raises(ValueError):
        packets.extract(parent, root)
    path = next((root / 'outcomes').glob('*.npz'))
    with np.load(path) as target:
        changed = dict(ids=target['ids'], y=target['y'] + 1)
    np.savez(path, **changed)
    with pytest.raises(ValueError):
        packets.audit(parent, root, outcomes=True)


@pytest.mark.parametrize('bad', ['bank', 'cli', 'method', 'nominee', 'receipt', 'final', 'resealed'])
def test_joint_preflight_precedes_reading_either_target(study, bad):
    parent, root = study
    packets.extract(parent, root)
    if bad == 'resealed':
        path = next((root / 'calibration').glob('Melbourne-*.npz'))
        with np.load(path) as original:
            sample = dict(original)
        sample['y'][0] += 1
        np.savez(path, **sample)
        roster = root / 'Melbourne.json'
        record = json.loads(roster.read_text())
        record['donors'][path.stem]['calibration_sha256'] = digest(path)
        roster.write_text(json.dumps(record))
    issue(root, bad)
    if bad == 'final':
        next((root / 'final').glob('Melbourne-*.npz')).write_bytes(b'changed')
    # Keep the inventory intact. Premature file reads would raise IsADirectoryError.
    for path in (root / 'parent_targets').glob('*.npz'):
        path.rename(path.with_suffix('.sealed'))
        path.mkdir()
    with pytest.raises(ValueError):
        packets.extract(parent, root, outcomes=True)
    assert not (root / 'outcomes').exists()


@pytest.mark.parametrize('bad', ['parent', 'design', 'count', 'calibration', 'targets', 'alignment'])
def test_tampering_or_incomplete_projection_never_released(study, bad):
    parent, root = study
    outcomes = bad in ('targets', 'alignment')
    if outcomes:
        packets.extract(parent, root)
        issue(root, bad)
        if bad == 'targets':
            next((root / 'parent_targets').glob('Melbourne-*.npz')).write_bytes(b'changed')
    elif bad == 'count':
        path = parent / 'Miami.json'
        record = json.loads(path.read_text())
        record['donors'].popitem()
        record['eligible'] -= 1
        path.write_text(json.dumps(record))
        pin(parent, root)
    elif bad == 'parent':
        seal(parent, 'inputs', reversed(inputs(parent)))
    elif bad == 'design':
        (root / 'parent_inputs.sha256').write_text('')
    else:
        next((parent / 'calibration').glob('*.npz')).write_bytes(b'changed')
    with pytest.raises(ValueError):
        packets.extract(parent, root, outcomes=outcomes)
    assert not (root / ('outcomes' if outcomes else 'calibration')).exists()
