"""Simulated paired cells and signed receipts for two independent reference budgets."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import repeat_external_audit as independent
from scripts import repeat_external_packets as packets
from scripts import repeat_external_panel as panel
from scripts.repeat_panel_holdout import digest


def seal(root, name, files):
    path = root / (name + '.sha256')
    path.write_text(''.join(f'{digest(f)}  {f.relative_to(root)}\n' for f in files))
    receipt = dict(stage=name, files=len(files), release=digest(path))
    (root / (name + '.json')).write_text(json.dumps(receipt))
    return receipt


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root, sources = tmp_path / 'work', tmp_path / 'raw'
    sources.mkdir()
    for key in ('cava.json', 'GSE190570_Metadata.csv.gz', 'GSE190570_Antibodies_Raw.csv.gz',
                'immuno_keys.tsv', 'fake.h5'):
        (sources / key).write_text('synthetic')
    (sources / 'immuno.json').write_text(json.dumps({'files': {'fake.h5': 'synthetic'}}))
    receipt = seal(sources, 'sources', sorted(sources.iterdir()))
    recovery = Path('results/repeat_external_source_recovery.json')
    recovery.parent.mkdir()
    recovery.write_text(json.dumps(dict(sources=receipt)))
    pin = root / 'design' / recovery
    pin.parent.mkdir(parents=True)
    pin.write_bytes(recovery.read_bytes())
    design = seal(root, 'design', [pin])
    (root / 'design_verified.json').write_text(json.dumps(design))

    # Exercise the actual selection and independent audit with synthetic source readers.
    targets, labels = [], {}
    for site, initial in [('CAVA', 39), ('Immuno', 17)]:
        labels[site] = {f'{i}-{j}': (str(i), f'pool-{i % 2}') for i in range(initial)
                        for j in range(896 if i <= 15 else 2)}

    def read(folder, cells, markers):
        if len(markers) == 6:
            targets.append(len(cells))
        rows = {}
        for key in cells:
            i, j = map(int, key.split('-'))
            count = 0 if i == 15 and j == 0 else j + i + 1
            rows[key] = [count] * len(markers)
        return rows

    def project(cells, markers):
        return ((k, np.array(v, dtype=np.int32)) for k, v in read(sources, cells, markers).items())

    for site in ('CAVA', 'Immuno'):
        monkeypatch.setattr(panel, site.lower()+'_roster', lambda folder, k=site: labels[k])
        monkeypatch.setattr(panel, site.lower()+'_counts', read)
        monkeypatch.setattr(independent, site.lower(), lambda folder, k=site: (labels[k], project))
    return sources, root, labels, targets


def issue(sources, root, bad=None):
    verified = [json.loads((sources/'sources.json').read_bytes()), json.loads((root/'design.json').read_bytes())]
    inputs = [root/'attrition.json']
    advance, final, banks = [], [], {}
    for budget in ('full', 'short'):
        folder = root/budget
        banks[budget] = {}
        inputs.extend((folder/'calibration').glob('*.npz'))
        for kind, paths in (('standalone', advance), ('final', final)):
            (folder/kind).mkdir()
            for source in (folder/'calibration').glob('*.npz'):
                prediction = folder/kind/source.name
                prediction.write_bytes(b'forecast')
                paths.append(prediction)
        for site in panel.SITES:
            roster = folder/(site+'.json')
            inputs.append(roster)
            donors = json.loads(roster.read_bytes())['donors']
            bank = dict(methods=['rival', 'model'], nominee='model',
                        entries={k: 'a'*64 for k in donors}, cli={k: 'b'*64 for k in donors})
            if budget == 'short' and site == 'Immuno':
                if bad == 'cli':
                    bank['cli'].pop(next(iter(donors)))
                elif bad == 'nominee':
                    bank['nominee'] = 'rival'
                elif bad == 'methods':
                    bank['methods'][0] = 'other'
            path = folder/(site+'_bank.json')
            path.write_text(json.dumps(bank))
            banks[budget][site] = digest(path)
            final.append(path)
    verified.append(seal(root, 'inputs', inputs))
    verified.append(seal(root, 'advance', advance[1:] if bad == 'unsigned' else advance))
    signed = [root/f'{kind}.{suffix}' for kind in ('inputs', 'advance') for suffix in ('json', 'sha256')]
    verified.append(seal(root, 'issued', inputs + advance + final + signed))
    if bad == 'receipt':
        verified[0]['release'] = 'c'*64
    elif bad == 'banks':
        del banks['full']['CAVA']
    elif bad == 'final':
        final[0].write_bytes(b'changed')
    elif bad == 'extra':
        (root/'short/standalone/unexpected.npz').touch()
    elif bad == 'roster':
        (root/'short/Immuno.json').write_text('{}')
    (root/'authorized.json').write_text(json.dumps(dict(verified=verified, utc='test', banks=banks)))


def test_reference_projection_and_joint_release(study):
    sources, root, _, targets = study
    packets.extract(sources, root)
    report = packets.audit(sources, root)
    assert set(targets) == {15 * 128}
    for site in panel.SITES:
        assert report['full'][site]['participants'] == 15
        assert report['short'][site]['reference_values'] == 15 * 16 * 6
        roster = json.loads((root/'full'/(site+'.json')).read_bytes())
        assert roster['initial'] == (39 if site == 'CAVA' else 17)
        assert roster['eligible'] == len(roster['donors']) == 15
        for key, entry in roster['donors'].items():
            assert key == site+'-'+sha256(f"{site}/{entry['person']}".encode()).hexdigest()[:16]
            path = 'calibration/'+key+'.npz'
            with np.load(root/'full'/path) as full, np.load(root/'short'/path) as short:
                for k in full.files:
                    expected = full[k] if k in ('query', 'ids') else full[k][:16]
                    np.testing.assert_array_equal(short[k], expected, strict=True)
    targets.clear()
    issue(sources, root)
    packets.extract(sources, root, outcomes=True)
    report = packets.audit(sources, root, outcomes=True)
    assert set(targets) == {15 * 768}
    assert report['short']['Immuno']['query_values'] == 15 * 768 * 6
    with pytest.raises(ValueError):
        packets.extract(sources, root)
    p = next((root/'short/outcomes').glob('*.npz'))
    with np.load(p) as saved:
        wrong = dict(ids=saved['ids'], y=saved['y'] + 1)
    np.savez(p, **wrong)
    with pytest.raises(ValueError):
        packets.audit(sources, root, outcomes=True)


@pytest.mark.parametrize('bad', ['size', 'groups'])
def test_attrition_before_any_target_counts(study, bad):
    sources, root, labels, targets = study
    if bad == 'size':
        labels['Immuno'].pop('0-0')
    else:
        labels['Immuno'] = {k: (v[0], 'one') for k, v in labels['Immuno'].items()}
    with pytest.raises(ValueError, match='eligib'):
        packets.extract(sources, root)
    assert not targets
    report = json.loads((root/'attrition.json').read_bytes())
    assert report['CAVA']['eligible'] == 15
    assert report['Immuno']['eligible'] == (14 if bad == 'size' else 15)
    assert not (root/'full/calibration').exists()


@pytest.mark.parametrize('bad', ['receipt', 'banks', 'nominee', 'methods', 'cli', 'extra', 'roster', 'final',
                                 'unaligned', 'standalone', 'unsigned'])
def test_no_query_read_on_partial_or_inconsistent_release(study, bad):
    sources, root, _, targets = study
    packets.extract(sources, root)
    targets.clear()
    if bad == 'unaligned':
        # Valid digests are insufficient when the short reference hides the wrong rows.
        path = next((root/'short/calibration').glob('Immuno-*.npz'))
        with np.load(path) as old:
            packet = dict(old)
        packet['y'] = packet['y'][::-1]
        np.savez(path, **packet)
        roster = root/'short/Immuno.json'
        record = json.loads(roster.read_bytes())
        record['donors'][path.stem]['calibration_sha256'] = digest(path)
        roster.write_text(json.dumps(record))
    issue(sources, root, bad)
    if bad == 'standalone':
        next((root/'short/standalone').glob('*.npz')).write_bytes(b'changed')
    with pytest.raises(ValueError):
        packets.extract(sources, root, outcomes=True)
    assert not targets
    assert not (root/'full/outcomes').exists()


def test_source_and_design_are_pinned(study):
    sources, root, _, targets = study
    (sources/'fake.h5').write_text('edited')
    with pytest.raises(ValueError):
        packets.extract(sources, root)
    seal(sources, 'sources', sorted(p for p in sources.iterdir() if p.name != 'sources.sha256'))
    with pytest.raises(ValueError):
        packets.extract(sources, root)
    assert not targets


def test_changed_design_prevents_all_reads(study):
    sources, root, _, targets = study
    Path('results/repeat_external_source_recovery.json').write_text('{}')
    with pytest.raises(ValueError):
        packets.extract(sources, root)
    assert not targets


def test_changed_queries_block_both_outputs(study, monkeypatch):
    sources, root, _, _ = study
    packets.extract(sources, root)
    issue(sources, root)
    original = panel.packets

    def permuted(sources, site, *, outcomes):
        for person, pool, count, packet in original(sources, site, outcomes=outcomes):
            if site == 'Immuno':
                packet['ids'] = packet['ids'][::-1]
            yield person, pool, count, packet

    monkeypatch.setattr(panel, 'packets', permuted)
    with pytest.raises(ValueError, match='query order'):
        packets.extract(sources, root, outcomes=True)
    assert all(not (root/b/'outcomes').exists() for b in packets.BUDGETS)
