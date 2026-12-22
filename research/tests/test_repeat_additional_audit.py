"""Tiny two-site synthetic packet audit, with inaccessible values outside the split."""
import gzip
from hashlib import sha256
import json

import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts import repeat_additional_audit as review


def hashed(text):
    return sha256(text.encode()).hexdigest()


def write_raw(folder, key, ids, cells, tags):
    # Reverse all antigen positions. Off-split negative integers must never be projected.
    if tags is None:
        files = {'h5':folder/(key+'.h5')}
        sparse = csc_matrix(cells[:, ::-1].T)
        with h5py.File(files['h5'], 'w') as archive:
            group = archive.create_group('matrix')
            group['barcodes'] = np.array(ids, dtype='S')
            group['shape'] = sparse.shape
            group['indptr'] = sparse.indptr.astype('u4')
            group['indices'], group['data'] = sparse.indices, sparse.data
    else:
        files = {f:folder/(key+'_'+f+'.gz') for f in ('barcodes', 'features', 'matrix')}
        files['barcodes'].write_bytes(gzip.compress(('\n'.join(ids)+'\n').encode()))
        files['features'].write_bytes(gzip.compress(b'synthetic'))
        raw = np.column_stack((cells[:, ::-1], tags))
        records = [f'{j+1} {i+1} {raw[i,j]}\n' for i,j in zip(*raw.nonzero())]
        header = f'%%MatrixMarket matrix coordinate integer general\n26 {len(ids)} {len(records)}\n'
        files['matrix'].write_bytes(gzip.compress((header+''.join(reversed(records))).encode()))
    return files


def setup_packets(tmp_path, monkeypatch, release):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(review, 'MINIMUM', 2)
    root, sources = tmp_path/'receipts', tmp_path/'archives'
    (root/'design').mkdir(parents=True)
    (root/'calibration').mkdir()
    if release:
        (root/'outcomes').mkdir()
    (tmp_path/'plan').write_text('v1')
    (root/'design'/'plan').write_text('v1')
    design = hashed('v1')+'  design/plan\n'
    (root/'design.sha256').write_text(design)
    for name in ('design.json', 'design_verified.json'):
        (root/name).write_text(json.dumps(dict(stage='design', release=hashed(design))))
    bank_hashes, inventory = {}, {}
    for site in ('Miami', 'Melbourne'):
        (sources/site).mkdir(parents=True)
        donors = {}
        # The same barcode is valid in two Miami files. Melbourne shares one batch.
        groups = [('A',), ('B',), ('C',)] if site == 'Miami' else [('A', 'B', 'C', 'D', 'E', 'F')]
        for n, people in enumerate(groups):
            gsm = f'GSM{site}{n}'
            count = 900*min(len(people), 3)
            ids = [f'barcode-{i}' for i in range(count)]
            x = np.zeros((count, 7), dtype=np.int32)
            y = np.full((count, 6), -1, dtype=np.int32)
            tags = None if site == 'Miami' else np.zeros((count, 13), dtype=np.int32)
            for block, person in enumerate(people[:3]):
                start = 900*block
                valid = list(range(start, start+{'A':897, 'B':896, 'C':895}[person]))
                ids[start+899] = ids[start+898]
                x[valid, np.arange(len(valid))%7] = np.arange(len(valid))+1
                x[start+898:start+900] = 4
                if tags is not None:
                    tags[start:start+900, 2*block] = 12
                    tags[start:start+900, [1,3,5,12]] = 3  # Exact 4× and 50% boundaries.
                    if person == 'C':
                        x[start+895:start+898] = 1
                        tags[start+895, 12] = 4  # Control as runner-up.
                        tags[start+896, 11] = 1  # Total fraction fails.
                        tags[start+897, 1] = 50  # Later visit wins.
                if len(valid) < 896:
                    continue
                prefix = f'surface-v1/{site}/{person}/{gsm}/'
                ordered = sorted(valid, key=lambda i:hashed(prefix+ids[i]))
                ref, query = ordered[:128], ordered[128:896]
                y[ref] = np.arange(128*6).reshape(128, 6)%37
                token = site+'-'+hashed(site+'/'+person)[:16]
                calibration = root/'calibration'/(token+'.npz')
                np.savez(calibration, x=x[ref], reference_ids=np.array(ids)[ref], query=x[query],
                         ids=np.array(ids)[query], y=y[ref])
                donors[token] = dict(pool='batch', calibration_sha256=review.digest(calibration))
                if release:
                    y[query] = np.arange(768*6).reshape(768, 6)%41
                    np.savez(root/'outcomes'/calibration.name, ids=np.array(ids)[query], y=y[query])
            files = write_raw(sources/site, gsm, ids, np.column_stack((x, y)), tags)
            inventory[gsm] = dict(
                site=site, people=people, batch='batch', shape=(13 if tags is None else 26, count),
                urls={k:'https://test.invalid/'+p.name for k,p in files.items()},
                sha256={k:review.digest(p) for k,p in files.items()},
                markers=list(range(12, -1, -1)), hto=[] if tags is None else list(range(13, 26)),
                tags=() if tags is None else ('A','','B','','C','','D','','E','','F','',''))
        roster = dict(site=site, initial=sum(map(len, groups)), eligible=len(donors), donors=donors)
        (root/(site+'.json')).write_text(json.dumps(roster))
        if release:
            codes = {k:'e'*64 for k in donors}
            bank = root/(site+'_bank.json')
            bank.write_text(json.dumps(dict(nominee=review.NOMINEE, entries=codes, cli=codes)))
            bank_hashes[site] = review.digest(bank)
    if release:
        (root/'authorized.json').write_text(json.dumps(dict(banks=bank_hashes, verified=True, utc='t')))
    lines = [sample['sha256'][k] + '  ' + sample['site'] + '/' + url.rsplit('/', 1)[-1] + '\n'
             for sample in inventory.values() for k, url in sample['urls'].items()]
    (root/'matrix.sha256').write_text(''.join(reversed(lines)))
    monkeypatch.setattr(review, 'inventory', lambda _: inventory)
    return sources, root


@pytest.mark.parametrize('release', [False, True])
def test_mixed_tag_calls_exact_thresholds_and_scoped_duplicates(tmp_path, monkeypatch, release):
    report = review.audit(*setup_packets(tmp_path, monkeypatch, release), outcomes=release)
    for site in ('Miami', 'Melbourne'):
        assert report[site] == dict(participants=2, visible_values=2*896*7, reference_values=2*128*6,
                                    query_cells=2*768, query_values=2*768*6*release, batch_sizes={'batch':2})


def test_bank_rechecked_after_reference_projection(tmp_path, monkeypatch):
    sources, root = setup_packets(tmp_path, monkeypatch, True)
    original = review.check_targets

    def change_after_reference(*args, query):
        assert not query
        original(*args, query=False)
        (root/'Miami_bank.json').write_text('{}')

    monkeypatch.setattr(review, 'check_targets', change_after_reference)
    with pytest.raises(ValueError, match='Changed forecast bank'):
        review.audit(sources, root, outcomes=True)


def test_scalar_tag_calls_exclude_ties_and_winning_late_or_control_tags():
    tags = ('A', '', 'B', '', 'C', '', 'D', '', 'E', '', 'F', '', '')
    for i, label in enumerate(tags):
        row = [0]*13
        row[i] = 9
        assert review.day_zero(row, tags) == ''
        row[i] += 1
        assert review.day_zero(row, tags) == label
        row[(i+2)%13] = 10
        assert review.day_zero(row, tags) == ''


@pytest.mark.parametrize('defect', ['design', 'source', 'manifest', 'authorization', 'bank', 'entries', 'cli',
                                    'nominee', 'missing', 'calibration', 'small'])
def test_stop_before_projection(tmp_path, monkeypatch, defect):
    sources, root = setup_packets(tmp_path, monkeypatch, True)
    if defect == 'design':
        (tmp_path/'plan').write_text('changed')
    elif defect == 'source':
        next((sources/'Melbourne').glob('*matrix.gz')).write_bytes(b'changed')
    elif defect == 'manifest':
        path = root/'matrix.sha256'
        path.write_text(path.read_text()+path.read_text().splitlines()[0]+'\n')
    elif defect == 'authorization':
        (root/'authorized.json').write_text('{"banks":{}}')
    elif defect == 'missing':
        next((root/'outcomes').glob('Miami-*.npz')).unlink()
    elif defect == 'calibration':
        next((root/'calibration').glob('Miami-*.npz')).write_bytes(b'changed')
    elif defect == 'small':
        monkeypatch.setattr(review, 'MINIMUM', 3)
    else:
        path = root/'Melbourne_bank.json'
        bank = json.loads(path.read_bytes())
        bank[defect] = 'other' if defect == 'nominee' else {}
        path.write_text(json.dumps(bank))
        if defect != 'bank':
            path_auth = root/'authorized.json'
            auth = json.loads(path_auth.read_bytes())
            auth['banks']['Melbourne'] = review.digest(path)
            path_auth.write_text(json.dumps(auth))
    monkeypatch.setattr(review, 'rectangle', lambda *_:pytest.fail('early projection'))
    monkeypatch.setattr(np, 'load', lambda *_a, **_kw:pytest.fail('early packet'))
    with pytest.raises(ValueError):
        review.audit(sources, root, outcomes=True)


@pytest.mark.parametrize('field', ['pool', 'ids', 'reference_ids', 'x', 'query', 'y', 'extra',
                                   'outcome_ids', 'outcome_y', 'outcome_extra'])
def test_reject_inconsistent_receipts_even_when_resigned(tmp_path, monkeypatch, field):
    release = field.startswith('outcome_')
    sources, root = setup_packets(tmp_path, monkeypatch, release)
    path = root/'Melbourne.json'
    roster = json.loads(path.read_bytes())
    token, donor = next(iter(roster['donors'].items()))
    if field == 'pool':
        donor['pool'] = 'another'
    else:
        packet = root/('outcomes' if release else 'calibration')/(token+'.npz')
        with np.load(packet) as arrays:
            changed = dict(arrays)
        name = field.removeprefix('outcome_')
        if name == 'extra':
            changed[name] = np.array([4])
        else:
            changed[name][:2] = changed[name][1::-1]
        np.savez(packet, **changed)
        if not release:
            donor['calibration_sha256'] = review.digest(packet)
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        review.audit(sources, root, outcomes=release)
