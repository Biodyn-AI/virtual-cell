import gzip
import hashlib
import json

import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts import repeat_sparse_audit as audit


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_berlin_points_handle_empty_columns_and_block_boundaries(tmp_path):
    with h5py.File(tmp_path / 'synthetic.h5', 'w') as group:
        group['shape'] = (4, 4)
        group['indptr'] = [0, 4, 4, 6, 8]
        group['indices'] = [1, 2, 3, 0, 1, 2, 1, 0]
        group['data'] = [0, np.nan, np.nan, 2, np.nan, np.nan, 1, 7]
        actual = audit.berlin_rectangle(group, (4, 4), [0, 1], [3, 0, 1], block=3)
        assert actual.tolist() == [[7, 1], [2, 0], [0, 0]]
        # The first explicit zero and its duplicate are in different index blocks.
        group['indices'][3] = 1
        with pytest.raises(ValueError, match='Repeated'):
            audit.berlin_rectangle(group, (4, 4), [0, 1], [3, 0, 1], block=3)


def matrices(folder, key, site, ids, counts):
    # Reverse all antigen rows and prepend an inaccessible unrelated feature.
    raw = np.vstack((np.full(len(ids), -9, dtype='i4'), counts.T[::-1]))
    if site == 'Stanford':
        files = {k: folder / (key + '_' + k + '.gz') for k in ('barcodes', 'features', 'matrix')}
        files['barcodes'].write_bytes(gzip.compress(('\n'.join(ids) + '\n').encode()))
        files['features'].write_bytes(gzip.compress(b'synthetic dictionary'))
        rows = [f'{r+1} {c+1} {raw[r,c]}\n' for r, c in zip(*raw.nonzero())]
        header = f'%%MatrixMarket matrix coordinate integer general\n14 {len(ids)} {len(rows)}\n'
        files['matrix'].write_bytes(gzip.compress((header + ''.join(reversed(rows))).encode()))
    else:
        files = {'h5': folder / (key + '.h5')}
        sparse = csc_matrix(raw)
        with h5py.File(files['h5'], 'w') as stream:
            group = stream.create_group('matrix')
            group['barcodes'] = np.array(ids, dtype='S')
            group['shape'] = sparse.shape
            group['indices'], group['indptr'], group['data'] = sparse.indices, sparse.indptr, sparse.data
    return files


def study(tmp_path, monkeypatch, *, release=False):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(audit, 'MINIMUM', 2)
    source, root = tmp_path / 'source', tmp_path / 'study'
    (root / 'calibration').mkdir(parents=True)
    (root / 'design').mkdir()
    (root / 'design/plan').write_text('fixed')
    (tmp_path / 'plan').write_text('fixed')
    manifest = sha('fixed') + '  design/plan\n'
    (root / 'design.sha256').write_text(manifest)
    for name in ('design.json', 'design_verified.json'):
        (root / name).write_text(json.dumps(dict(stage='design', release=sha(manifest))))
    if release:
        (root / 'outcomes').mkdir()
    # A later and larger Stanford sample has the lowest lexical key. The earlier
    # visit with 895 positives fails only after both duplicated positions vanish.
    groups = {
        'Stanford': [
            ('GSM1', 'p', 3, 899, False),
            ('GSM2', 'p', 0, 895, False),
            ('GSM3', 'p', 2, 897, True),
            ('GSM4', 'q', 0, 896, True),
            ('GSM5', 'r', 0, 895, False),
        ],
        'Berlin': [('left', 'left', 0, 898, True), ('right', 'right', 0, 897, True)],
    }
    roster, hashes, allow, banks = {}, {}, {}, {}
    for site, samples in groups.items():
        (source / site).mkdir(parents=True)
        donors = {}
        for key, person, rank, positive, selected in samples:
            ids = ['dup-1', 'dup-1'] + [f'cell-{j}-1' for j in range(902)]
            valid = list(range(2, 2 + positive))
            if site == 'Berlin':
                # Only this prefix's exact V1 whitelist is allowed, even when
                # the same cell names also occur in another raw file.
                shift = int(key == 'right')
                valid = [i + shift for i in valid]
                allow[key] = {ids[i] for i in valid} | {'dup-1'}
            x = np.zeros((len(ids), 7), dtype='i4')
            x[:2] = 4
            x[valid, np.arange(len(valid)) % 7] = np.arange(len(valid)) + 1
            if site == 'Berlin':
                x[[i for i in range(len(ids)) if ids[i] not in allow[key]]] = -4
            prefix = f'surface-v1/{site}/{person}/{key}/'
            order = sorted(valid, key=lambda i: sha(prefix + ids[i]))
            ref, query = order[:128], order[128:896]
            y = np.full((len(ids), 6), -1, dtype='i4')
            if selected:
                y[ref] = np.arange(128 * 6).reshape(128, 6) % 31
                if release:
                    y[query] = np.arange(768 * 6).reshape(768, 6) % 29
            files = matrices(source / site, key, site, ids, np.column_stack((x, y)))
            hashes.update({str(p.relative_to(source)): digest(p) for p in files.values()})
            urls = {k: 'https://example.org/' + p.name for k, p in files.items()}
            roster[key] = dict(
                site=site,
                person=person,
                rank=rank,
                batch='same',
                urls=urls,
                visit='V1' if site == 'Berlin' else str(rank),
            )
            if not selected:
                continue
            token = site + '-' + sha(site + '/' + person)[:16]
            path = root / 'calibration' / (token + '.npz')
            np.savez(
                path,
                x=x[ref],
                reference_ids=np.array(ids)[ref],
                query=x[query],
                ids=np.array(ids)[query],
                y=y[ref],
            )
            donors[token] = dict(
                source_key=key,
                pool='same',
                batch='same',
                count=len(ids),
                repeated_positions=2,
                eligible=positive,
                calibration_sha256=digest(path),
            )
            if release:
                np.savez(root / 'outcomes' / path.name, ids=np.array(ids)[query], y=y[query])
        initial = len({v[1] for v in samples})
        site_record = dict(site=site, initial=initial, eligible=len(donors), donors=donors)
        (root / f'{site}.json').write_text(json.dumps(site_record))
        if release:
            entries = {k: 'c' * 64 for k in donors}
            receipt = root / f'{site}_bank.json'
            receipt.write_text(json.dumps(dict(nominee='sparse', entries=entries, cli=entries)))
            banks[site] = digest(receipt)
    if release:
        (root / 'authorized.json').write_text(json.dumps(dict(banks=banks, verified=True, utc='test')))
    (source / 'matrix.json').write_text(json.dumps(hashes))
    (root / 'matrix.sha256').write_text(digest(source / 'matrix.json') + '  matrix.json\n')
    monkeypatch.setattr(audit, 'inventory', lambda _: roster)
    monkeypatch.setattr(audit, 'berlin_ids', lambda _: allow)
    monkeypatch.setattr(audit, 'markers', lambda *_: (14, list(range(13, 0, -1))))
    return source, root


@pytest.mark.parametrize('release', [False, True])
def test_earliest_eligible_exact_berlin_masks_and_shared_batches(tmp_path, monkeypatch, release):
    report = audit.verify(*study(tmp_path, monkeypatch, release=release), outcomes=release)
    for site in ('Stanford', 'Berlin'):
        assert report[site]['participants'] == 2
        assert report[site]['visible_values'] == 2 * 896 * 7
        assert report[site]['reference_values'] == 2 * 128 * 6
        assert report[site].get('query_values', 0) == 2 * 768 * 6 * release
    assert 'cell-' not in json.dumps(report)


@pytest.mark.parametrize(
    'change',
    [
        'design',
        'source',
        'manifest',
        'auth',
        'bank',
        'entries',
        'cli',
        'nominee',
        'incomplete',
        'calibration',
        'minimum',
    ],
)
def test_no_packets_or_values_before_verification(tmp_path, monkeypatch, change):
    source, root = study(tmp_path, monkeypatch, release=True)
    if change == 'design':
        (tmp_path / 'plan').write_text('other')
    elif change == 'source':
        (source / 'Berlin/right.h5').write_bytes(b'changed')
    elif change == 'manifest':
        (source / 'matrix.json').write_text('{}')
    elif change == 'auth':
        (root / 'authorized.json').write_text('{"banks":{}}')
    elif change == 'calibration':
        next((root / 'calibration').glob('Berlin-*.npz')).write_bytes(b'changed')
    elif change == 'incomplete':
        next((root / 'outcomes').glob('Berlin-*.npz')).unlink()
    elif change == 'minimum':
        monkeypatch.setattr(audit, 'MINIMUM', 15)
    else:
        bank = root / 'Berlin_bank.json'
        record = json.loads(bank.read_text())
        record['entries' if change == 'bank' else change] = 'other' if change == 'nominee' else {}
        bank.write_text(json.dumps(record))
        if change != 'bank':
            auth = root / 'authorized.json'
            receipt = json.loads(auth.read_text())
            receipt['banks']['Berlin'] = digest(bank)
            auth.write_text(json.dumps(receipt))
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('early packet read'))
    monkeypatch.setattr(audit, 'rectangle', lambda *_: pytest.fail('early count projection'))
    with pytest.raises(ValueError):
        audit.verify(source, root, outcomes=True)


@pytest.mark.parametrize(
    'key',
    [
        'pool',
        'batch',
        'source_key',
        'count',
        'eligible',
        'repeated_positions',
        'initial',
        'x',
        'query',
        'ids',
        'reference_ids',
        'y',
        'phenotype',
        'outcome_y',
        'outcome_ids',
        'outcome_extra',
    ],
)
def test_inconsistent_resigned_packets_fail(tmp_path, monkeypatch, key):
    outcomes = key.startswith('outcome_')
    source, root = study(tmp_path, monkeypatch, release=outcomes)
    path = root / 'Stanford.json'
    roster = json.loads(path.read_text())
    token, donor = next(iter(roster['donors'].items()))
    if key == 'initial':
        roster['initial'] += 1
    elif key in donor:
        donor[key] = 'wrong'
    else:
        packet = root / ('outcomes' if outcomes else 'calibration') / (token + '.npz')
        with np.load(packet) as arrays:
            altered = dict(arrays)
        name = key.removeprefix('outcome_')
        if name in altered:
            altered[name][:2] = altered[name][1::-1]
        else:
            altered[name] = np.array([3])
        np.savez(packet, **altered)
        if not outcomes:
            donor['calibration_sha256'] = digest(packet)
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        audit.verify(source, root, outcomes=outcomes)
