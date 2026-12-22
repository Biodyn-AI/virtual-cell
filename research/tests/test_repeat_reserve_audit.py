import gzip
import hashlib
import json

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts import repeat_reserve_audit as audit


def store(group, dense):
    matrix = csr_matrix(dense)
    group.attrs['shape'] = matrix.shape
    group['indptr'], group['indices'] = matrix.indptr, matrix.indices
    group.create_dataset('data', data=matrix.data, compression='gzip')


def test_blocked_address_selection_ignores_poisoned_entries(tmp_path, monkeypatch):
    requests = []
    read = audit.points

    def trace(values, locations):
        requests.extend(locations.tolist())
        return read(values, locations)

    monkeypatch.setattr(audit, 'points', trace)
    with h5py.File(tmp_path/'csr.h5', 'w') as group:
        store(group, [[3, np.nan, 1], [0, 0, 0], [np.nan, 0, np.nan], [0, np.nan, 5]])
        projected = audit.extract(group, [3, 0, 1], [2, 0], block=2)
        assert projected.tolist() == [[5, 0], [1, 3], [0, 0]]
        assert sorted(requests) == [0, 2, 6]
        requests.clear()
        group['indices'][2] = 0
        with pytest.raises(ValueError):
            audit.extract(group, [0], [0])
        assert not requests


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_one_original_channel_then_one_participant_per_pool():
    specs = [('p', 'alpha', 'batch5', 901), ('p', 'alpha', 'batch3b', 901),
             ('p', 'beta', 'batch2', 901), ('q', 'q1', 'batch3a', 898),
             ('r', 'r1', 'batch6a', 500), ('r', 'r1', 'batch6b', 500),
             ('s', 's1', 'batch7a', 896), ('s', 's1', 'batch8a', 897)]
    keys = [(p, s, c) for p, s, c, n in specs for _ in range(n)]
    ids = np.array([f'cell-{i}' for i in range(len(keys))])
    picked = audit.select('MGB', keys, ids, np.ones(len(keys), dtype=bool))
    winner = min([('p', 'alpha', 'batch3b'), ('q', 'q1', 'batch3a')],
                 key=lambda k: sha('surface-v1/MGB/' + '/'.join(k)))
    assert len(picked) == 2
    for key in [winner, ('s', 's1', 'batch8a')]:
        stem = 'MGB-' + sha('MGB/' + key[0])[:16]
        pool, eligible, rows = picked[stem]
        assert pool == key[-1][:-1]
        candidates = [i for i, group in enumerate(keys) if group == key]
        assert eligible == len(candidates)
        prefix = 'surface-v1/MGB/' + '/'.join(key) + '/'
        assert list(rows) == sorted(candidates, key=lambda i: sha(prefix + ids[i]))[:896]


def categories(obs, key, strings, legacy):
    labels, codes = np.unique(strings, return_inverse=True)
    if legacy:
        obs[key] = codes
        obs['__categories/' + key] = labels.astype('S')
    else:
        obs[key + '/codes'] = codes
        obs[key + '/categories'] = labels.astype('S')


def test_missing_numeric_and_categorical_lps_times(tmp_path):
    with h5py.File(tmp_path/'fields.h5', 'w') as obs:
        obs['hours'] = [np.nan, 3.0]
        obs['__categories/codes'] = [b'3h']
        obs['codes'] = [-1, 0]
        assert audit.labels(obs, 'hours').tolist() == ['nan', '3.0']
        assert audit.labels(obs, 'codes').tolist() == ['', '3h']


def fixture(tmp_path, monkeypatch, *, release=False):
    source, root = tmp_path/'sources', tmp_path/'packets'
    source.mkdir()
    (root/'calibration').mkdir(parents=True)
    if release:
        (root/'outcomes').mkdir()
    banks = {}
    monkeypatch.setattr(audit, 'load_keys', lambda _: {'sample': 'official'})
    for site, channel in [('Newcastle', 'sample'), ('MGB', 'batch09a')]:
        ids = np.array([f'code{i:04}' for i in range(904)])
        prefix = f'surface-v1/{site}/official/sample/{channel}/'
        ordered = sorted(range(900), key=lambda i: sha(prefix + ids[i]))
        ref, query = ordered[:128], ordered[128:896]
        x = np.arange(len(ids)*20, dtype='i4').reshape(-1, 20) % 29
        x[900], x[901:] = 0, -7
        y = np.full((len(ids), 7), -777, dtype='i4')
        y[ref] = np.arange(128*7).reshape(128, 7) % 31
        if release:
            y[query] = np.arange(768*7).reshape(768, 7) % 17
        raw = np.column_stack((x, y, np.full(len(ids), -8, dtype='i4')))[:, ::-1]
        path = source/audit.FILES[site]
        with h5py.File(path, 'w') as h:
            obs = h.create_group('obs')
            obs.attrs['_index'] = 'barcodekey'
            obs['barcodekey'] = ids.astype('S')
            categories(obs, 'sample_id', ['sample']*len(ids), site == 'Newcastle')
            if site == 'Newcastle':
                categories(obs, 'Site', ['Ncl']*903 + ['Other'], True)
                categories(obs, 'Resample', ['Initial']*902 + ['R', 'R'], True)
                categories(obs, 'time_after_LPS', ['nan']*600 + ['']*301 + ['1', '', ''], True)
                var = h.create_group('var')
                names = ('CD3 CD20 CD25 CD27 CD45RO CD69 B3GAT1 IL7R TIGIT CD226 PD1 ITGAE LAMP1 '
                         'PVR ICOSLG CD40LG ICOS CCR6 CXCR5 CD1C CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR')
                var['_index'] = [b'gene'] + [('AB_' + k).encode() for k in names.split()[::-1]]
                categories(var, 'feature_types', ['Gene Expression'] + ['Antibody Capture']*27, True)
                store(h.create_group('layers/raw'), raw)
            else:
                categories(obs, 'donor', ['official']*len(ids), False)
                categories(obs, 'batch', [channel]*len(ids), False)
                categories(obs, 'time_point', ['D0']*903 + ['D1'], False)
                categories(obs, 'adt_status', ['measured']*902 + ['other', 'measured'], False)
                obs['has_adt'] = np.arange(len(ids)) != 901
                names = ('CD3 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT CD226 CD279 CD103 CD107a '
                         'CD155 CD275 CD154 CD278 CD196 CD185 CD1c CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR other')
                var = h.create_group('raw/var')
                var.attrs['_index'] = 'featurekey'
                var['id'] = [f'C{i:04}'.encode() for i in reversed(range(28))]
                var['featurekey'] = [f'C{i:04}-label'.encode() for i in reversed(range(28))]
                with gzip.open(source/'GSE309086_feature_reference_acute.csv.gz', 'wt') as stream:
                    stream.write('id,name,feature_type\n')
                    for i, marker in enumerate(names.split()):
                        stream.write(f'ADT_C{i:04},{marker},Antibody Capture\n')
                reference = source/'GSE309086_feature_reference_acute.csv.gz'
                monkeypatch.setattr(audit, 'FEATURES', audit.digest(reference))
                store(h.create_group('raw/X'), raw)
        monkeypatch.setitem(audit.SHA, site, audit.digest(path))
        stem = site + '-' + sha(site + '/official')[:16]
        packet = root/'calibration'/(stem+'.npz')
        np.savez(packet, x=x[ref], y=y[ref], query=x[query], ids=ids[query], reference_ids=ids[ref])
        donor = dict(pool='batch09' if site == 'MGB' else channel, eligible=900,
                     calibration_sha256=audit.digest(packet))
        (root/(site+'.json')).write_text(json.dumps(dict(site=site, donors={stem:donor})))
        if release:
            np.savez(root/'outcomes'/packet.name, ids=ids[query], y=y[query])
            receipt = root/(site+'_bank.json')
            receipt.write_text(json.dumps({'entries': {stem: 'c'*64}}))
            banks[site] = audit.digest(receipt)
    if release:
        (root/'authorized.json').write_text(json.dumps(dict(banks=banks)))
    return source, root


@pytest.mark.parametrize('release', [False, True])
def test_end_to_end_with_poisoned_unrequested_counts(tmp_path, monkeypatch, release):
    report = audit.verify(*fixture(tmp_path, monkeypatch, release=release), outcomes=release)
    assert set(report) == {'MGB', 'Newcastle'}
    for site in report.values():
        assert site['participants'] == 1
        assert site['visible_values'] == 896 * 20
        assert site['reference_values'] == 128 * 7
        assert site.get('query_values', 0) == 768 * 7 * release
    assert 'official' not in json.dumps(report)


def test_feature_reference_replacement_rejected(tmp_path, monkeypatch):
    source, root = fixture(tmp_path, monkeypatch)
    with gzip.open(source/'GSE309086_feature_reference_acute.csv.gz', 'at') as stream:
        stream.write('ADT_C9999,other2,Antibody Capture\n')
    with pytest.raises(ValueError, match='reference'):
        audit.verify(source, root)


@pytest.mark.parametrize('damage', ['missing_bank', 'stale_hash', 'missing_packet', 'entries', 'calibration'])
def test_both_banks_and_all_packets_before_reading_any_values(tmp_path, monkeypatch, damage):
    source, root = fixture(tmp_path, monkeypatch, release=True)
    bank = root/'MGB_bank.json'
    if damage == 'missing_bank':
        (root/'authorized.json').write_text('{"banks": {}}')
    elif damage == 'missing_packet':
        next((root/'outcomes').glob('Newcastle-*.npz')).unlink()
    elif damage == 'calibration':
        next((root/'calibration').glob('MGB-*.npz')).write_bytes(b'changed')
    else:
        bank.write_text('{"entries": {}}')
        if damage == 'entries':
            auth = root/'authorized.json'
            receipt = json.loads(auth.read_text())
            receipt['banks']['MGB'] = audit.digest(bank)
            auth.write_text(json.dumps(receipt))
    monkeypatch.setattr(audit, 'points', lambda *_: pytest.fail('Raw read before release'))
    monkeypatch.setattr(np, 'load', lambda *_a, **_k: pytest.fail('Packet read before release'))
    with pytest.raises(ValueError):
        audit.verify(source, root, outcomes=True)


@pytest.mark.parametrize('field', ['ids', 'reference_ids', 'x', 'query', 'y', 'eligible', 'pool'])
def test_even_resigned_inconsistent_inputs_are_rejected(tmp_path, monkeypatch, field):
    source, root = fixture(tmp_path, monkeypatch)
    path = root/'MGB.json'
    roster = json.loads(path.read_text())
    stem, donor = next(iter(roster['donors'].items()))
    if field in donor:
        donor[field] = 'incorrect'
    else:
        packet = root/'calibration'/(stem+'.npz')
        with np.load(packet) as arrays:
            changed = dict(arrays)
        changed[field][:2] = changed[field][1::-1]
        np.savez(packet, **changed)
        donor['calibration_sha256'] = audit.digest(packet)
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        audit.verify(source, root)


@pytest.mark.parametrize('field', ['ids', 'y'])
def test_bad_released_packet_is_detected(tmp_path, monkeypatch, field):
    source, root = fixture(tmp_path, monkeypatch, release=True)
    packet = next((root/'outcomes').glob('MGB-*.npz'))
    with np.load(packet) as arrays:
        changed = dict(arrays)
    changed[field][:2] = changed[field][1::-1]
    np.savez(packet, **changed)
    with pytest.raises(ValueError):
        audit.verify(source, root, outcomes=True)
