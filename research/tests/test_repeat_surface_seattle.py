"""Use generated SDRF rows and small synthetic tables only."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import repeat_surface_seattle as su


def specimen(person, visit):
    return su.Sample(f'INCOV{person:03}', f'INCOV{person:03}-{visit}',
                     f'heathlab_dc_9_17_pbmc_pro_library_{person}_{1 if visit=="BL" else 2}.txt.gz')


def test_sdrf_pairing_and_files(tmp_path):
    rows = [['Source Name', 'Characteristics[individual]', 'Characteristics[disease]',
             'Characteristics[sampling time point]', 'Extract Name', 'Assay Name',
             'Factor Value[sampling time point]', 'Derived Array Data File', 'Derived Array Data File'],
            ['Healthy_Mix_donor1', 'Healthy_Mix_donor1', 'normal', '', '', '', '', '', ''],
            ['Healthy_CL2', 'Healthy_CL2', 'normal', '', '', '', '', '', '']]
    expected = [specimen(1, 'BL'), specimen(1, 'AC'), specimen(101, 'BL')]
    for donor, name, filename in expected:
        time = name if donor == 'INCOV101' else name[-2:]
        rows.append([name, donor, 'COVID-19', time, name, name, time, 'other.gz', filename])
    index = ''.join(f'<a href="{s.filename}">' for s in expected)
    def parse():
        with (tmp_path/'su-study.tsv').open('w') as stream:
            csv.writer(stream, delimiter='\t').writerows(rows)
        (tmp_path/'su-files.html').write_text(index)
        return su.samples(tmp_path)
    assert sorted(parse()) == sorted(expected)
    index = ''
    with pytest.raises(ValueError):
        parse()
    index = ''.join(f'<a href="{s.filename}">' for s in expected)
    for column, invalid in ((0, 'INCOV001-AC'), (1, 'INCOV001'), (3, 'AC'), (5, 'INCOV101-AC'),
                            (8, expected[1].filename), (7, expected[-1].filename)):
        old, rows[-1][column] = rows[-1][column], invalid
        with pytest.raises(ValueError):
            parse()
        rows[-1][column] = old
    rows.append(rows[-1])
    with pytest.raises(ValueError):
        parse()


def write_sample(root, sample, n, eligible, poison=False):
    folder = root/'sources'
    folder.mkdir(exist_ok=True)
    path = folder/sample.filename
    keys = [f'cell-{j}' for j in range(n)]
    namespace = f'Seattle/{sample.person}/{sample.name}'
    order = sorted(range(eligible), key=lambda j: hashlib.sha256(
        f'surface-v1/{namespace}/{keys[j]}'.encode()).digest())
    with gzip.open(path, 'wt') as stream:
        stream.write('cell\t' + '\t'.join(reversed(su.ANTIGENS)) + '\n')
        for i, barcode in enumerate(keys):
            values = [str(i+j+1) if i<eligible or j>=20 else '0' for j in range(27)]
            if poison and i not in order[:128]:
                values[20:] = ['masked']*7
            stream.write(barcode+'\t'+'\t'.join(reversed(values))+'\n')
    return np.array(order)


def seal(root):
    paths = []
    for path in (root/'calibration').glob('*.npz'):
        forecast = root/'confirmation'/path.name
        forecast.parent.mkdir(exist_ok=True)
        with np.load(path) as cal:
            np.savez(forecast, ids=cal['ids'], source=su.digest(path),
                     cdf=np.zeros((768,7,64), dtype=np.float32))
        paths.append(f'{su.digest(forecast)}  confirmation/{path.name}\n')
    manifest = root/'issued.sha256'
    manifest.write_text(''.join(paths))
    (root/'issued.json').write_text(json.dumps({'release':su.digest(manifest)}))


def test_masked_cells_are_never_converted_for_calibration(tmp_path):
    sample = specimen(1, 'BL')
    write_sample(tmp_path, sample, 900, 896, poison=True)
    su.extract(tmp_path, [sample])
    assert not (tmp_path/'outcomes').exists()
    with pytest.raises(FileNotFoundError):
        su.extract(tmp_path, [sample], outcomes=True)
    seal(tmp_path)
    with pytest.raises(ValueError, match='count'):
        su.extract(tmp_path, [sample], outcomes=True)


def test_one_visit_per_participant_eligible_then_lexicographic(tmp_path):
    visits = [specimen(1, 'BL'), specimen(1, 'AC'), specimen(2, 'BL'),
              specimen(2, 'AC'), specimen(3, 'BL')]
    orders = [write_sample(tmp_path, sample, 920-i, n)
              for i,(sample,n) in enumerate(zip(visits, (897,897,898,896,895)))]
    su.extract(tmp_path, visits)
    seal(tmp_path)
    su.extract(tmp_path, visits, outcomes=True)
    info = json.loads((tmp_path/'Seattle.json').read_text())
    assert info['initial'] == 3 and info['excluded'] == 1 and len(info['donors']) == 2
    for i in [1,2]:
        sample, order = visits[i], orders[i][:896]
        token = hashlib.sha256(f'Seattle/{sample.person}'.encode()).hexdigest()[:16]
        name = f'Seattle-{token}'
        assert info['donors'][name]['visit'] == sample.name[-2:]
        with np.load(tmp_path/'calibration'/(name+'.npz')) as cal, \
                np.load(tmp_path/'outcomes'/(name+'.npz')) as out:
            counts = order[:,None] + np.arange(1,28)
            np.testing.assert_equal(cal['x'], counts[:128,:20])
            np.testing.assert_equal(cal['y'], counts[:128,20:])
            np.testing.assert_equal(cal['query'], counts[128:,:20])
            np.testing.assert_equal(out['y'], counts[128:,20:])
            np.testing.assert_equal(out['ids'], cal['ids'])
            assert not set(cal['reference_ids']).intersection(out['ids'])
    next((tmp_path/'confirmation').glob('*.npz')).write_bytes(b'changed')
    with pytest.raises(ValueError, match='[Ff]orecast'):
        su.extract(tmp_path, visits, outcomes=True)


@pytest.mark.parametrize('bad', ['-1', '0.5', 'nan', 'inf', '2147483648', ''])
def test_rejects_transformed_or_invalid_counts(bad):
    with pytest.raises(ValueError, match='count'):
        su.count(bad.encode())


def test_requires_all_markers_and_distinct_cell_ids(tmp_path):
    path = tmp_path/'sample.gz'
    for panel in [su.ANTIGENS[:-1], (*su.ANTIGENS,'CD3'), su.ANTIGENS]:
        with gzip.open(path,'wt') as stream:
            stream.write('id\t'+'\t'.join(panel)+'\n')
            stream.write(('a'+'\t1'*len(panel)+'\n')*2)
        with pytest.raises(ValueError, match='marker' if len(panel)!=27 else 'barcode'):
            su.read_panel(path)
