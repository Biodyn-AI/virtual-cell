"""Synthetic archives only. No released scores or participant data are needed."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import repeat_bridge_inputs as bridge
from scripts.repeat_panel_holdout import digest


def sample(n, code=0):
    return dict(x=np.full((n, 7), code + 1, dtype='i4'),
                y=np.arange(n * 6, dtype='i4').reshape(n, 6) + code,
                reference_ids=np.array([f'cell-{j}' for j in range(n)]))


def person(n=16, code=0):
    return dict(**sample(n, code), query=np.ones((768, 7), dtype='i4'),
                ids=np.array([f'query-{j}' for j in range(768)]))


def test_select_is_order_independent_and_requires_two_distinct_helpers():
    tokens = [f'p{i}' for i in range(17)]
    expected = sorted(tokens, key=lambda k: sha256(f'bridge-v1/Test/{k}'.encode()).digest())[:2]
    for choices in (tokens, reversed(tokens)):
        a, b = bridge.select('Test', choices)
        assert list(a) == expected
        assert list(b) == sorted(set(tokens) - set(expected))
    for choices in (tokens[:-1], tokens + [tokens[1]]):
        with pytest.raises(ValueError):
            bridge.select('Test', choices)


def test_assemble_namespaces_repeated_raw_ids_between_people():
    recipient = person()
    helpers = [sample(56, 1), sample(56, 2)]
    joined = bridge.assemble(recipient, helpers)
    assert joined.keys() == recipient.keys()
    for name in ('x', 'y'):
        expected = np.concatenate([p[name] for p in (recipient, *helpers)])
        np.testing.assert_array_equal(joined[name], expected, strict=True)
    for name in ('query', 'ids'):
        np.testing.assert_array_equal(joined[name], recipient[name], strict=True)
    np.testing.assert_array_equal(joined['reference_ids'][:16], recipient['reference_ids'])
    assert len(set(joined['reference_ids']) | set(joined['ids'])) == 896


@pytest.mark.parametrize('bad', ['x', 'y', 'empty', 'dup', 'overlap', 'dtype', 'extra', 'count', 'query'])
def test_bad_row_or_packet(bad):
    recipient = person()
    helpers = [sample(56, 1), sample(56, 2)]
    if bad == 'x':
        helpers[1]['x'] = helpers[1]['x'][:-1]
    if bad == 'y':
        helpers[0]['y'][0, 0] = -1
    if bad == 'empty':
        recipient['query'][0] = 0
    if bad == 'dup':
        helpers[0]['reference_ids'][1] = 'cell-0'
    if bad == 'overlap':
        recipient['ids'][0] = 'cell-0'
    if bad == 'dtype':
        recipient['x'] = recipient['x'].astype(float)
    if bad == 'extra':
        helpers[0]['query'] = recipient['query']
    if bad == 'count':
        helpers.pop()
    if bad == 'query':
        recipient['query'] = recipient['query'][:, :-1]
    with pytest.raises(ValueError):
        bridge.assemble(recipient, helpers)


def seal(root, name, files):
    manifest = root/(name+'.sha256')
    manifest.write_text(''.join(f'{digest(root/f)}  {f}\n' for f in files))
    rec = dict(release=digest(manifest), stage=name, files=len(files))
    (root/(name+'.json')).write_text(json.dumps(rec))
    return rec


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('results').mkdir()
    history = {}
    for kind, n, nominee in [('sparse', 128, 'sparse'), ('short', 16, 'reliability')]:
        root = tmp_path/kind
        (root/'calibration').mkdir(parents=True)
        inputs, banks = [], {}
        for site, count in [('Stanford', 19), ('Berlin', 17)]:
            donors = {}
            for i in range(count):
                key = f'{site}-{i:016x}'
                path = root/'calibration'/(key+'.npz')
                packet = person(n, i)
                if n == 128:
                    # Excluded rows and query members cannot enter a helper packet.
                    packet['x'][56:] = -1
                    packet['query'] = np.array([None], dtype=object)
                np.savez_compressed(path, **packet)
                donors[key] = dict(pool=str(i%2), batch=str(i%2), source_key=key,
                                   calibration_sha256=digest(path))
                inputs.append(str(path.relative_to(root)))
            roster = dict(site=site, initial=count, eligible=count, donors=donors)
            (root/(site+'.json')).write_text(json.dumps(roster))
            inputs.append(site+'.json')
            entries = {k: 'a'*64 for k in donors}
            bank = root/(site+'_bank.json')
            bank.write_text(json.dumps(dict(nominee=nominee, entries=entries, cli=entries)))
            banks[site] = digest(bank)
        (root/'authorized.json').write_text(json.dumps(dict(banks=banks)))
        stages = dict(inputs=seal(root, 'inputs', inputs),
                      issued=seal(root, 'issued', inputs + [k+'_bank.json' for k in banks]),
                      scored=seal(root, 'scored', ['authorized.json']))
        if kind == 'short':
            stages['parent_inputs'] = history['sparse']['inputs']
        history[kind] = stages
        Path(f'results/repeat_{kind}_recovery.json').write_text(json.dumps(dict(stages=stages)))
    return tmp_path/'sparse', tmp_path/'short'


def test_release_only_opens_selected_calibrations_and_required_members(study, monkeypatch):
    parent, short = study
    allowed = set()
    for site in ('Stanford', 'Berlin'):
        roster = json.loads((short/(site+'.json')).read_bytes())
        helpers, recipients = bridge.select(site, roster['donors'])
        allowed.update(parent/'calibration'/(k+'.npz') for k in helpers)
        allowed.update(short/'calibration'/(k+'.npz') for k in recipients)
    opened = set()
    original, member = Path.open, ZipFile.open

    def guard(path, *args, **kwargs):
        if path.suffix == '.npz':
            assert path in allowed
            opened.add(path)
        assert 'outcomes' not in path.parts and 'scores' not in path.name
        return original(path, *args, **kwargs)

    def guard_member(archive, name, *args, **kwargs):
        if archive.filename and Path(archive.filename).is_relative_to(parent):
            assert name in ('x.npy', 'y.npy', 'reference_ids.npy')
        return member(archive, name, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guard)
    monkeypatch.setattr(ZipFile, 'open', guard_member)
    rows = list(bridge.released(parent, short))
    assert len(rows) == 32 and opened == allowed
    for site, key, helpers, packet in rows:
        assert key not in helpers and key.startswith(site+'-')
        for person_id, start, end in zip([key, *helpers], [0, 16, 72], [16, 72, 128], strict=True):
            np.testing.assert_array_equal(packet['x'][start:end], int(person_id.split('-')[1], 16)+1)


@pytest.mark.parametrize('file', ['inputs.sha256', 'issued.sha256', 'Stanford_bank.json',
                                  'Berlin.json', 'authorized.json', 'helper', 'recipient'])
def test_release_rejects_modified_metadata_or_packets(study, file):
    parent, short = study
    if file in ('helper', 'recipient'):
        keys = json.loads((short/'Stanford.json').read_bytes())['donors']
        helpers, recipients = bridge.select('Stanford', keys)
        root, token = (parent, helpers[0]) if file == 'helper' else (short, recipients[0])
        path = root/'calibration'/(token+'.npz')
    else:
        path = short/file
    with path.open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError):
        list(bridge.released(parent, short))


def test_new_local_receipt_cannot_replace_pinned_history(study):
    parent, short = study
    seal(short, 'issued', ['Berlin_bank.json'])
    with pytest.raises(ValueError, match='historical release'):
        list(bridge.released(parent, short))


def test_helper_id_must_remain_disjoint_after_adding_namespace():
    recipient = person()
    recipient['ids'] = recipient['ids'].astype('U32')
    recipient['ids'][0] = 'helper0/cell-0'
    with pytest.raises(ValueError, match='collides'):
        bridge.assemble(recipient, [sample(56), sample(56)])


def test_fortran_order_cannot_be_read_as_a_row_prefix(tmp_path):
    packet = person(128)
    packet['x'] = np.asfortranarray(packet['x'])
    path = tmp_path/'source.npz'
    np.savez_compressed(path, **packet)
    with pytest.raises(ValueError, match='C-order'):
        bridge.helper_prefix(path)
