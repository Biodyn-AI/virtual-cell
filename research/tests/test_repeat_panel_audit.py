import hashlib
import json

import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts import repeat_panel_audit as audit
from scripts.repeat_nih_visits import Cell


def store(group, dense):
    sparse = csc_matrix(dense)
    group['shape'] = dense.shape
    group['indices'] = sparse.indices
    group['indptr'] = sparse.indptr
    group.create_dataset('data', data=sparse.data, compression='gzip')


def test_only_requested_offsets_including_empty_and_permuted_columns(tmp_path, monkeypatch):
    requested = []
    original = audit.points

    def trace(values, offsets):
        requested.extend(offsets.tolist())
        return original(values, offsets)

    monkeypatch.setattr(audit, 'points', trace)
    with h5py.File(tmp_path/'synthetic.h5', 'w') as group:
        store(group, np.array([[8, 0, np.nan, 3], [np.nan, 0, np.nan, np.nan], [1, 0, 0, 7]]))
        observed = audit.extract(group, [3, 1, 0], [2, 0])
        assert observed.tolist() == [[7, 3], [0, 0], [1, 8]]
        assert sorted(requested) == [0, 2, 5, 7]
        group['indices'][1] = 0
        requested.clear()
        with pytest.raises(ValueError):
            audit.extract(group, [0], [0])
        assert not requested


def test_visible_eligibility_precedence_and_no_pool_merging():
    groups = {}
    for donor, sample, pool, total, positive in [('P', 'B', '1', 930, 900), ('P', 'A', '10', 900, 900),
                                               ('P', 'A', '2', 901, 900), ('P', 'A', '1', 960, 896),
                                               ('Q', 'A', '2', 800, 800), ('Q', 'A', '1', 800, 800)]:
        groups[donor, sample, pool] = [
            (f'{sample}/{pool}/{i}', np.full(20, i < positive), None, i) for i in reversed(range(total))]
    selected = audit.pick('Xvir', groups)
    assert set(selected) == {'P'}
    sample, pool, total, eligible, chosen = selected['P']
    assert (sample, pool, total, eligible) == ('A', '2', 901, 900)
    assert len({c[0] for c in chosen}) == 896
    assert all(c[-1] < 900 for c in chosen)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def build_study(tmp_path, monkeypatch, *, release=False):
    raw, output = tmp_path/'sources', tmp_path/'output'
    (output/'calibration').mkdir(parents=True)
    (raw/'metadata').mkdir(parents=True)
    inventory, assignments, xvir = [], [], []
    monkeypatch.setattr(audit, 'FILES', {'NIH': 2, 'Xvir': 2})
    banks = {}
    if release:
        (output/'outcomes').mkdir()
    for site, sample in [('NIH', 'T1'), ('Xvir', 'P-A')]:
        directory = raw/'reserved'/site
        directory.mkdir(parents=True)
        codes = []
        for lane in (1, 2):
            for i in range(450):
                barcode = f'code{i}'
                if site == 'NIH':
                    assignments.append((Cell('P', sample, 'B2', lane, barcode), False))
                    codes.append(f'B2/{lane}/{barcode}')
                else:
                    library = f'XVIR1-POOL-SCG{lane}'
                    codes.append(library + '_' + barcode)
                    xvir.append((library, 'P', sample, 2, codes[-1]))
        visible = np.arange(900 * 20, dtype='i4').reshape(900, 20) % 17
        visible[-1] = 0
        order = sorted(range(899), key=lambda i: hashlib.sha256(
            f'surface-v1/{site}/P/{sample}/2/{codes[i]}'.encode()).digest())
        y = np.full((900, 7), -777, dtype='i4')
        y[order[:128]] = np.arange(128 * 7).reshape(128, 7) % 19
        if release:
            y[order[128:896]] = np.arange(768 * 7).reshape(768, 7) % 17
        for lane in (1, 2):
            if site == 'NIH':
                filename = f'GSM{lane}_B2_10xlane{lane:02}_CSP_filtered_feature_bc_matrix.h5'
            else:
                filename = f'GSM{lane}_XVIR1-POOL-SCC{lane}.h5'
            path = directory/filename
            section = slice((lane-1)*450, lane*450)
            with h5py.File(path, 'w') as stream:
                group = stream.create_group('matrix' if site == 'NIH' else 'unknown')
                group['barcodes'] = [v.split('/')[-1].encode() for v in codes[section]]
                labels = [v.encode() for v in reversed(audit.PANEL[site])]
                if site == 'NIH':
                    group['features/name'] = group['features/id'] = labels
                    group['features/feature_type'] = [b'Antibody Capture'] * 27
                else:
                    group['gene_names'] = labels
                store(group, np.column_stack([visible[section], y[section]]).T[::-1])
            inventory.append(dict(name=filename, site=site, bytes=path.stat().st_size,
                                  sha256=digest(path.read_bytes())))
        stem = site + '-' + digest(f'{site}/P'.encode())[:16]
        bank = output/'calibration'/f'{stem}.npz'
        np.savez(bank, reference_ids=np.array(codes)[order[:128]], ids=np.array(codes)[order[128:896]],
                 x=visible[order[:128]], y=y[order[:128]], query=visible[order[128:896]])
        donor = dict(count=900, eligible=899, pool='2', sample_sha256=digest(sample.encode()),
                     calibration_sha256=digest(bank.read_bytes()))
        roster = dict(site=site, initial=1, excluded=0, donors={stem: donor})
        (output/f'{site}.json').write_text(json.dumps(roster))
        if release:
            np.savez(output/'outcomes'/bank.name, ids=np.array(codes)[order[128:896]], y=y[order[128:896]])
            receipt = output/f'{site}_bank.json'
            receipt.write_text(json.dumps({'entries': {stem: 'c'*64}}))
            banks[site] = digest(receipt.read_bytes())
    if release:
        (output/'authorized.json').write_text(json.dumps({'banks': banks}))
    (raw/'public_antibodies.json').write_text(json.dumps(inventory))
    assignments.extend([(Cell('P', 'T2', 'B2', 1, 'later'), False), (Cell('Z', 'T1', 'B2', 1, 'absent'), True)])
    keys = {('B2', 'P', 'HTO1'): 'T1', ('B2', 'P', 'HTO2'): 'T2', ('B2', 'Z', 'HTO1'): 'T0',
            ('B2', 'Z', 'HTO2'): 'T1'}
    monkeypatch.setattr(audit, 'assignment_keys', lambda _: (keys, set(keys)))
    monkeypatch.setattr(audit, 'linked', lambda _: iter(assignments))
    monkeypatch.setattr(audit, 'identifier_rows', lambda _: iter(xvir))
    return raw, output


@pytest.fixture
def study(tmp_path, monkeypatch):
    return build_study(tmp_path, monkeypatch)


@pytest.fixture
def released(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'PARTICIPANTS', {'NIH': 1, 'Xvir': 1})
    return build_study(tmp_path, monkeypatch, release=True)


def test_two_sites_exact_order_and_configured_reference_counts_only(study):
    report = audit.verify(*study)
    for site in ('NIH', 'Xvir'):
        assert report[site]['participants'] == 1
        assert report[site]['reference_values'] == 896
        assert report[site]['visible_values'] == 896 * 20
    assert 'code' not in json.dumps(report)


@pytest.mark.parametrize('field', ['ids', 'reference_ids', 'x', 'query', 'y', 'pool', 'count'])
def test_any_bank_change_with_matching_digest_is_detected_before_unsafe_reads(study, monkeypatch, field):
    raw, output = study
    path = output/'Xvir.json'
    roster = json.loads(path.read_text())
    stem, = roster['donors']
    bank = output/'calibration'/f'{stem}.npz'
    if field in ('pool', 'count'):
        roster['donors'][stem][field] = 99
    else:
        with np.load(bank) as archive:
            arrays = dict(archive)
        arrays[field] = arrays[field][::-1]
        np.savez(bank, **arrays)
        roster['donors'][stem]['calibration_sha256'] = digest(bank.read_bytes())
    path.write_text(json.dumps(roster))
    if field != 'y':
        monkeypatch.setattr(audit, 'check_reference', lambda *args: pytest.fail('unconfirmed references'))
    with pytest.raises(ValueError):
        audit.verify(raw, output)


def test_post_release_matches_order_rows_counts_and_totals_only_on_request(released):
    assert 'query_values' not in audit.verify(*released)['NIH']
    report = audit.verify(*released, outcomes=True)
    for site in ('NIH', 'Xvir'):
        assert report[site]['participants'] == 1
        assert report[site]['query_cells'] == 768
        assert report[site]['query_values'] == 768 * 7
        assert report[site]['query_count_sum'] == sum(i % 17 for i in range(768 * 7))
    assert 'code' not in json.dumps(report)


@pytest.mark.parametrize('bad', ['authorization', 'NIH_bank', 'Xvir_bank', 'missing', 'extra', 'cases'])
def test_release_requires_all_files_and_authorization_before_source_reads(released, monkeypatch, bad):
    raw, output = released
    if bad == 'authorization':
        (output/'authorized.json').write_text('{"banks": {}}')
    elif bad.endswith('_bank'):
        (output/f'{bad}.json').write_text('{}')
    elif bad == 'missing':
        next((output/'outcomes').glob('Xvir-*.npz')).rename(output/'missing.npz')
    elif bad == 'extra':
        np.savez(output/'outcomes'/'NIH-spurious.npz', ids=[], y=[])
    else:
        monkeypatch.setattr(audit, 'PARTICIPANTS', {'NIH': 1, 'Xvir': 2})
    monkeypatch.setattr(audit, 'collect', lambda *_: pytest.fail('source read before authorization'))
    with pytest.raises(ValueError):
        audit.verify(raw, output, outcomes=True)


@pytest.mark.parametrize('bad', ['ids', 'short', 'extra', 'dtype', 'changed'])
def test_released_packets_are_verified_by_id_feature_and_saved_measurement(released, bad, monkeypatch):
    raw, output = released
    path = next((output/'outcomes').glob('Xvir-*.npz'))
    with np.load(path) as archive:
        packet = dict(archive)
    if bad == 'ids':
        packet['ids'] = packet['ids'][::-1]
    elif bad == 'short':
        packet['y'] = packet['y'][:-1]
    elif bad == 'extra':
        packet['unexpected'] = 1
    elif bad == 'dtype':
        packet['y'] = packet['y'].astype(float)
    else:
        # A marker exchange leaves the aggregate sum unchanged.
        packet['y'] = packet['y'][:, ::-1]
    np.savez(path, **packet)
    if bad != 'changed':
        original = audit.compare_points

        def references_only(site, requests):
            assert sum(map(len, requests.values())) == 128
            return original(site, requests)

        monkeypatch.setattr(audit, 'compare_points', references_only)
    with pytest.raises(ValueError):
        audit.verify(raw, output, outcomes=True)
