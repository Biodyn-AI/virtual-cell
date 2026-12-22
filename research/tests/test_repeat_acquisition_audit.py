import gzip
import hashlib
import json

import numpy as np
import pytest

from scripts import repeat_acquisition_audit as audit
from scripts.repeat_acquisition_keys import ANTIGENS


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def build(tmp_path, monkeypatch, *, release=False):
    source, root = tmp_path/'source', tmp_path/'run'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(audit, 'MINIMUM', 1)
    (root/'calibration').mkdir(parents=True)
    (root/'design').mkdir()
    (root/'design/plan').write_text('registered')
    (tmp_path/'plan').write_text('registered')
    manifest = sha('registered') + '  design/plan\n'
    (root/'design.sha256').write_text(manifest)
    for file in ('design.json', 'design_verified.json'):
        (root/file).write_text(json.dumps(dict(stage='design', release=sha(manifest))))
    if release:
        (root/'outcomes').mkdir()
    inventory, banks = {}, {}
    markers = ('CD3 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT CD226 CD279 CD103 CD107a CD155 '
               'CD275 CD154 CD278 CD196 CD185 CD1c CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR').split()
    for site, people in [('Chongqing', ['HC01', 'IC02']), ('HCC', ['B-03', 'A-05'])]:
        (source/site).mkdir(parents=True)
        donors = {}
        for person in people:
            gsm = f'GSM{len(inventory)}'
            paths = {k: source/site/(gsm+k+'.gz') for k in ('barcodes', 'features', 'matrix')}
            urls = {k: 'https://example.org/' + p.name for k,p in paths.items()}
            inventory[gsm] = dict(site=site, person=person, urls=urls)
            features = ['CD3\tCD3\tGene Expression']
            for key, name in ANTIGENS.items():
                species = 'human/mouse/rat' if name == 'CD278' else 'human'
                pair = f'C{key}\tC{key}-{name}' if site == 'Chongqing' else f'{name}\t{key} anti-{species} {name}'
                features.append(pair+'\tAntibody Capture')
            paths['features'].write_bytes(gzip.compress(('\n'.join(features)+'\n').encode()))
            ids = np.array([f'cell-{j}' for j in range(900)])
            paths['barcodes'].write_bytes(gzip.compress(('\n'.join(ids)+'\n').encode()))
            n = 895 if person == 'IC02' else 897
            x = np.zeros((900,20),dtype='i4')
            x[np.arange(n),np.arange(n)%20] = np.arange(n)+1
            prefix = f'surface-v1/{site}/{person}/{gsm}/'
            order = sorted(range(n),key=lambda j:sha(prefix+ids[j]))
            ref, query = order[:128], order[128:896]
            y = np.full((900,7),-1,dtype='i4')
            if n >= 896:
                y[ref] = np.arange(128*7).reshape(128,7)
                if release:
                    y[query] = np.arange(768*7).reshape(768,7) % 29
            # Unavailable queries and every target of the excluded participant are poisonous.
            raw = np.column_stack((x,y))
            rows = [list(ANTIGENS.values()).index(name)+2 for name in markers]
            lines = [f'{rows[k]} {i+1} {raw[i,k]}\n' for i,k in zip(*np.nonzero(raw))]
            header = f'%%MatrixMarket matrix coordinate integer general\n%\n28 900 {len(lines)}\n'
            paths['matrix'].write_bytes(gzip.compress((header+''.join(reversed(lines))).encode()))
            if n < 896:
                continue
            stem = site+'-'+sha(site+'/'+person)[:16]
            path = root/'calibration'/(stem+'.npz')
            np.savez(path,x=x[ref],query=x[query],y=y[ref],reference_ids=ids[ref],ids=ids[query])
            donors[stem] = dict(pool=gsm,trial=person.startswith('B-'),count=len(ids),eligible=n,
                                calibration_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if release:
                np.savez(root/'outcomes'/path.name,ids=ids[query],y=y[query])
        roster = dict(site=site,initial=len(people),eligible=len(donors),donors=donors)
        (root/f'{site}.json').write_text(json.dumps(roster))
        if release:
            bank = json.dumps(dict(nominee='antibody',entries={key:'a'*64 for key in donors}))
            (root/f'{site}_bank.json').write_text(bank)
            banks[site] = sha(bank)
    if release:
        (root/'authorized.json').write_text(json.dumps(dict(banks=banks,verified=True,utc='test')))
    monkeypatch.setattr(audit, 'inventory', lambda _: inventory)
    return source, root


@pytest.mark.parametrize('released', [False, True])
def test_packets_and_excluded_person(tmp_path, monkeypatch, released):
    report = audit.verify(*build(tmp_path, monkeypatch, release=released), outcomes=released)
    assert report['Chongqing']['participants'] == 1
    assert report['HCC']['participants'] == 2
    assert report['HCC']['trial'] == 1
    assert report['HCC']['reference_values'] == 2*128*7
    assert report['HCC'].get('query_values', 0) == 2*768*7*released


@pytest.mark.parametrize('change', ['design', 'approval', 'bank', 'packet', 'missing', 'nominee', 'size'])
def test_seals_before_any_matrix_or_packet_read(tmp_path, monkeypatch, change):
    source, root = build(tmp_path, monkeypatch, release=True)
    if change == 'design':
        (tmp_path/'plan').write_text('changed')
    elif change == 'approval':
        (root/'authorized.json').write_text('{"banks":{}}')
    elif change == 'bank':
        (root/'HCC_bank.json').write_text('{}')
    elif change == 'nominee':
        bank = root/'HCC_bank.json'
        bank.write_text(bank.read_text().replace('antibody','other'))
        auth = root/'authorized.json'
        record = json.loads(auth.read_text())
        record['banks']['HCC'] = sha(bank.read_text())
        auth.write_text(json.dumps(record))
    elif change == 'packet':
        next((root/'calibration').glob('HCC-*.npz')).write_bytes(b'changed')
    elif change == 'size':
        monkeypatch.setattr(audit, 'MINIMUM', 15)
    else:
        next((root/'outcomes').glob('HCC-*.npz')).unlink()
    monkeypatch.setattr(audit, 'project', lambda *_: pytest.fail('early matrix read'))
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('early packet read'))
    with pytest.raises(ValueError):
        audit.verify(source, root, outcomes=True)


@pytest.mark.parametrize('field', ['pool', 'count', 'eligible', 'trial', 'x', 'query', 'y',
                                  'reference_ids', 'ids', 'outcome_ids', 'outcome_y', 'barcodes'])
def test_consistency_even_with_updated_digests(tmp_path, monkeypatch, field):
    outcome = field.startswith('outcome_')
    source, root = build(tmp_path, monkeypatch, release=outcome)
    path = root/'HCC.json'
    roster = json.loads(path.read_text())
    stem, donor = next(iter(roster['donors'].items()))
    if field == 'barcodes':
        barcode = source/'HCC'/(donor['pool']+'barcodes.gz')
        barcode.write_bytes(gzip.compress(gzip.decompress(barcode.read_bytes()).replace(b'cell-898', b'cell-899')))
    elif field in donor:
        donor[field] = 'bad'
    else:
        packet = root/('outcomes' if outcome else 'calibration')/(stem+'.npz')
        with np.load(packet) as arrays:
            changed = dict(arrays)
        key = field.removeprefix('outcome_')
        changed[key][:2] = changed[key][1::-1]
        np.savez(packet, **changed)
        if not outcome:
            donor['calibration_sha256'] = hashlib.sha256(packet.read_bytes()).hexdigest()
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        audit.verify(source, root, outcomes=outcome)
