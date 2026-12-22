"""Synthetic metadata and tag calls only. No raw assay file is required."""
import csv
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_additional_keys as keys


TAGS = ('A', '', 'B', '', 'C', '', 'D', '', 'E', '', 'F', '', '')


def test_day_zero_only_and_all_inclusive_thresholds():
    counts = np.zeros((11, 13), dtype=np.int32)
    counts[0, 0] = 9
    counts[1, 0] = 10
    counts[2, [2, 1, 3, 5, 12]] = [12, 3, 3, 3, 3]  # 4× and 50%, exactly.
    counts[3] = counts[2]
    counts[3, 11] = 1  # Other tags together exceed the winner.
    counts[4, [0, 12]] = [11, 3]  # Control as runner-up.
    counts[5, [0, 1]] = [12, 4]   # Day 7 as runner-up.
    counts[6, [0, 2]] = 10
    counts[7, [1, 0]] = [50, 10]
    counts[8, [12, 2]] = [50, 10]
    counts[9, [10, 4]] = [2**31 - 1, 2**30]  # No int32 multiplication overflow.
    assert keys.assign_hto(counts, TAGS).tolist() == ['', 'A', 'B'] + [''] * 8
    assert keys.assign_hto(np.zeros((0, 13), dtype=int), TAGS).shape == (0,)


def test_vectorized_matches_scalar_assignments():
    rng = np.random.default_rng(42)
    counts = rng.integers(0, 6, (500, 13))
    counts[np.arange(500), rng.integers(13, size=500)] += rng.integers(60, size=500)
    labels = []
    for row in counts.tolist():
        top, second = sorted(row, reverse=True)[:2]
        ok = top >= 10 and top > second and top >= 4 * second and 2 * top >= sum(row)
        labels.append(TAGS[row.index(top)] if ok else '')
    assert keys.assign_hto(counts, TAGS).tolist() == labels


@pytest.mark.parametrize('bad', [np.zeros((2, 12), int), np.ones(13, int),
                                  -np.ones((2, 13), int), np.ones((3, 13)) * 0.1,
                                  np.full((1, 13), 2**63, dtype=np.uint64)])
def test_invalid_tag_data(bad):
    with pytest.raises(ValueError):
        keys.assign_hto(bad, TAGS)


def test_ambiguous_or_short_tag_mapping():
    for tags in (TAGS[:-1], ('B', *TAGS[1:]), (*TAGS[:-1], 'Ctrl')):
        with pytest.raises(ValueError):
            keys.assign_hto(np.zeros((1, 13), int), tags)


def synthetic(root, monkeypatch, defect=''):
    pack = root/'meta'
    (pack/'dictionaries').mkdir(parents=True)
    sidecars = {}
    for site in keys.SITES:
        (root/site).mkdir()

    def table(name, header, rows):
        path = pack/name
        op = gzip.open if name.endswith('.gz') else open
        with op(path, 'wt', newline='') as stream:
            writer = csv.writer(stream, delimiter=',' if name.endswith('.gz') else '\t')
            writer.writerow(header.split())
            writer.writerows(rows)

    def sidecar(site, name, **fields):
        url = 'https://test.invalid/' + name
        fields.update(url=url, size=17, sha256=sha256(name.encode()).hexdigest())
        sidecars[name+'.json'] = fields
        (root/site/(name+'.json')).write_text(json.dumps(fields))
        return url

    labels = list(keys.INPUTS+keys.TARGETS) + ['CD45'] + [f'Other{i}' for i in range(123)]
    genes = ['PTPRC' if x in ('CD45RO', 'CD45RA', 'CD45') else x for x in labels]
    table('markers.tsv', 'marker miami_328561_id miami_328561_name melbourne_id melbourne_index_0 melbourne_feature',
          [[labels[i], f'C{i}', genes[i], f'W{i}', i, labels[i]] for i in range(13)])
    for name, prefix, names in [('GSE328561_feature_reference', 'C', genes),
                                ('GSE334503_feature_reference_ADT', 'W', labels)]:
        table('dictionaries/'+name+'.csv.gz', 'id name sequence',
              [[f'{prefix}{i}', label, f'tag{i}'] for i, label in enumerate(names)])
    miami = []
    for i, series in enumerate(['GSE254645']*7 + ['GSE306003']*8 + ['GSE328561']*3):
        gsm = f'GSM{100+i}'
        rows = [[200-j, f'{g}_tag{j}', g+'_TotalSeqC'] if i else [200-j, f'C{j}', g]
                for j, g in enumerate(genes)]
        if defect == 'duplicate_tag':
            rows[3][1] = rows[12][1]
        if defect == 'wrong_alias':
            rows[0][2] = 'CD45'
        url = sidecar('Miami', gsm+'_example.h5', shape=[201, 321], barcodes=321, rows=rows)
        miami.append([series, gsm, 'CP000' if defect == 'same_person' else f'CP{i:03}', '1m', 1, url, 17])
    miami.append(['GSE328561', 'GSM999', 'CP000', '24m', 0, 'not-requested', 17])
    table('miami.tsv', 'series gex_gsm provisional_donor age retain_candidate counts_url listed_bytes', miami)
    files, tags = [], []
    for j in range(5):
        batch, gsm = f'Batch{j+1}', f'GSM{200+j}'
        features = labels.copy()
        for i in range(13):
            number, visit = 6*j+i//2+1, 1+i%2
            person = f'Donor{number:03}' if i<12 else ''
            day = ('Day0postVax' if visit == 1 else 'Day7postVax') if person else ''
            feature = f'{number:03}-V{visit}' if person else 'Ctrl'
            features.append(feature)
            tags.append([batch, gsm, i+137, feature, person, day, int(day == 'Day0postVax')])
        if defect == 'misordered_tags':
            features[-1], features[-3] = features[-3], features[-1]
        for kind, fields in [('features', dict(rows=[[x] for x in features])),
                             ('barcodes', dict(barcodes=888)),
                             ('matrix', dict(shape=[150, 888, 1111], header='%%MatrixMarket matrix coordinate integer general'))]:
            url = sidecar('Melbourne', gsm+'_'+kind+'.gz', **fields)
            files.append([batch, gsm, kind, url, 17])
    table('melbourne_files.tsv', 'batch gsm kind url listed_bytes', files)
    table('melbourne.tsv', 'batch gsm feature_index_0 feature public_donor_label visit retain_candidate', tags)
    sums = ''.join(f'{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(pack)}\n'
                   for f in pack.rglob('*') if f.is_file())
    (pack/'SHA256SUMS').write_text(sums)
    monkeypatch.setattr(keys, 'METADATA_SHA256', sha256(sums.encode()).hexdigest())
    encoded = json.dumps(sidecars, sort_keys=True, separators=(',', ':')).encode()
    monkeypatch.setattr(keys, 'SIDECARS_SHA256', sha256(encoded).hexdigest())
    return pack


def test_inventory_and_conditional_assignments(tmp_path, monkeypatch):
    pack = synthetic(tmp_path, monkeypatch)
    roster = keys.inventory(tmp_path, pack)
    assert len(roster) == 23 and 'GSM999' not in roster
    for gsm in ('GSM100', 'GSM105'):
        assert roster[gsm]['markers'] == list(range(200, 187, -1))
        assert roster[gsm]['shape'] == (201, 321)
        assert roster[gsm]['batch'] == 'GSE254645'
    batch = roster['GSM200']
    assert batch['people'] == tuple(f'Donor{i:03}' for i in range(1, 7))
    assert batch['hto'] == list(range(137, 150))
    assert batch['markers'] == list(range(13))
    assert keys.assign_hto(10*np.eye(13, dtype=int), batch['tags']).tolist() == list(batch['tags'])
    assert batch['tags'][1::2] == ('',)*6 and batch['tags'][-1] == ''
    path = tmp_path/'Miami'/'GSM100_example.h5.json'
    fields = json.loads(path.read_bytes())
    fields['sha256'] = '0'*64
    path.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match='prefetch'):
        keys.inventory(tmp_path, pack)
    (pack/'markers.tsv').write_text('changed')
    with pytest.raises(ValueError, match='metadata'):
        keys.inventory(tmp_path, pack)


@pytest.mark.parametrize('defect', ['duplicate_tag', 'same_person', 'wrong_alias', 'misordered_tags'])
def test_inconsistent_metadata(tmp_path, monkeypatch, defect):
    pack = synthetic(tmp_path, monkeypatch, defect)
    with pytest.raises(ValueError):
        keys.inventory(tmp_path, pack)
