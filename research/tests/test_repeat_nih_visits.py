import csv
import gzip
import hashlib
from io import BytesIO
import tarfile

import h5py
import numpy as np
import pytest

from scripts import repeat_nih_visits as nih


def test_fixed_rule_includes_exact_boundaries_and_ignores_empty_weak_or_mixed():
    counts = np.array([[0, 0, 0, 0], [24, 0, 0, 0], [25, 0, 0, 0],
                       [0, 31, 3, 0], [0, 31, 4, 0], [0, 0, 32, 32],
                       [0, 0, 32, 0], [400, 49, 49, 2], [400, 49, 49, 3],
                       [0, 0, 0, 4999], [0, 0, 0, 5000], [63, 3, 3, 1],
                       [63, 3, 3, 2], [63, 4, 0, 0], [49, 0, 0, 0]])
    assert nih.tag_calls(counts).tolist() == [
        '', '', 'HTO1', 'HTO2', '', '', 'HTO3', 'HTO1', '',
        'HTO5', '', 'HTO1', 'HTO1', 'HTO1', 'HTO1']
    assert nih.tag_calls(counts, strict=True).tolist() == [
        '', '', '', '', '', '', '', '', '', 'HTO5', '', 'HTO1', '', '', '']


def write_csp(path, features=202):
    with h5py.File(path, 'w') as stream:
        matrix = stream.create_group('matrix')
        labels = [f'HTO{i}'.encode() for i in range(1, 11)] + [b'unused'] * (features - 10)
        matrix['features/id'] = matrix['features/name'] = labels
        matrix['shape'] = [features, 5]
        matrix['barcodes'] = [base * 16 + b'-1' for base in (b'A', b'C', b'G', b'T')] + [b'AC'*8 + b'-1']
        matrix['indptr'] = [0, 2, 2, 5, 6, 8]
        matrix['indices'] = [0, 3, 0, 4, 33, 2, 1, 99]
        matrix.create_dataset('data', data=[60, -8, 1, 26, -8, 99, 99, -8], compression='gzip', dtype='i4')


@pytest.mark.parametrize('features', [202, 203])
def test_sparse_reader_requests_tag_positions_only_and_respects_empty_columns(tmp_path, monkeypatch, features):
    path = tmp_path / 'matrix.h5'
    write_csp(path, features)
    original = nih.read_points
    requested = []

    def spy(dataset, offsets):
        requested.extend(offsets.tolist())
        return original(dataset, offsets)

    monkeypatch.setattr(nih, 'read_points', spy)
    barcodes, counts = nih.read_lane(path)
    assert requested == [0, 2, 3, 5, 6]
    assert len(barcodes) == 5
    assert counts.tolist() == [[60, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 26],
                               [0, 0, 99, 0], [0, 99, 0, 0]]


@pytest.mark.parametrize('field,offset,value', [('features/id', 4, b'HTO4'),
                                                ('features/name', 27, b'HTO3'),
                                                ('barcodes', 1, b'A'*16 + b'-1'),
                                                ('indices', 1, 0), ('indptr', 3, 7)])
def test_invalid_lane_rejected_before_fetching_any_value(tmp_path, field, offset, value, monkeypatch):
    path = tmp_path / 'matrix.h5'
    write_csp(path)
    with h5py.File(path, 'r+') as stream:
        stream['matrix'][field][offset] = value
    monkeypatch.setattr(nih, 'read_points', lambda *_: pytest.fail('unexpected value request'))
    with pytest.raises(ValueError):
        nih.read_lane(path)


def test_blinded_join_uses_exact_lane_and_never_promotes_later_visit(tmp_path, monkeypatch):
    meta = tmp_path / 'metadata'
    lanes = tmp_path / 'reserved' / 'NIH'
    meta.mkdir()
    lanes.mkdir(parents=True)
    monkeypatch.setattr('scripts.repeat_surface_nih_keys.LANES', {'B3': [1, 2]})
    with gzip.open(meta / 'liu-hashtags.csv.gz', 'wt') as stream:
        stream.write('Batch,Subject,x,Timepoint,Pool,Sorted\n'
                     'B3,ONE,ONE_HTO1,T1,1,na\nB3,ONE,ONE_HTO5,T0,5,na\n'
                     'B3,TWO,TWO_HTO1,HC,1,na\nB3,CHI014,CHI014_HTO3,HC,3,na\n')
    archive = meta / 'demuxletResults.fresh.tar.gz'
    with tarfile.open(archive, 'w:gz') as bundle, (meta / 'liu-files.txt').open('w') as listing:
        writer = csv.writer(listing, delimiter='\t')
        writer.writerow(['Name', 'Size'])
        for lane, donor in [(1, 'ONE'), (2, 'TWO')]:
            path = lanes / f'GSM{lane}_B3_10xlane{lane:02}_CSP_filtered_feature_bc_matrix.h5'
            write_csp(path)
            writer.writerow([path.name, path.stat().st_size])
            body = ('BARCODE\tDROPLET.TYPE\tBEST.GUESS\n'
                    f'AAAAAAAAAAAAAAAA-1\tSNG\t{donor},{donor},0\n'
                    'CCCCCCCCCCCCCCCC-1\tSNG\tTWO,TWO,0\n'
                    f'GGGGGGGGGGGGGGGG-1\tSNG\t{donor},{donor},0\n'
                    'TTTTTTTTTTTTTTTT-1\tSNG\tCHI014,CHI014,0\n'
                    'ACACACACACACACAC-1\tDBL\tONE,TWO,0.5\n'
                    'ATATATATATATATAT-1\tSNG\tONE,ONE,0\n').encode()
            member = tarfile.TarInfo(f'B3_10xlane{lane:02}_demuxed.best')
            member.size = len(body)
            bundle.addfile(member, BytesIO(body))
    monkeypatch.setattr(nih, 'ARCHIVE_SHA256', hashlib.sha256(archive.read_bytes()).hexdigest())
    assert list(nih.linked(tmp_path)) == [
        (('ONE', 'T1', 'B3', 1, 'A'*16+'-1'), True),
        (('ONE', 'T0', 'B3', 1, 'G'*16+'-1'), False),
        (('TWO', 'HC', 'B3', 2, 'A'*16+'-1'), True)]
    report = nih.summary(tmp_path)
    assert report['primary']['earliest_cells'] == 2
    assert report['strict']['earliest_cells'] == 1
    assert report['primary']['contradictions'] == 1
    assert report['primary']['called_singlets'] == 6
    assert report['primary']['all_by_batch']['B3'] == {'called': 6, 'unlisted': 1}
    assert report['primary']['eligible_donors'] == {'called': 0, 'unlisted': 0}
    assert report['primary']['capacity'][896] == 0
    assert all(value not in str(report) for value in ('ONE', 'TWO', 'CHI014', 'AAAAAAAAAA'))
    monkeypatch.setattr(nih, 'ARCHIVE_SHA256', 'oops')
    with pytest.raises(ValueError, match='archive'):
        nih.summary(tmp_path)


def test_diagnostics_pool_channels_and_count_contradictions_before_mapping(monkeypatch):
    keys = {('B2', 'ONE', 'HTO1'): 'T0', ('B2', 'ONE', 'HTO2'): 'T1', ('B3', 'TWO', 'HTO1'): 'HC'}
    monkeypatch.setattr(nih, 'assignment_keys', lambda _: (keys, set(keys)))

    def simulated(root, audit):
        audit['primary', 'B2', 'ONE', True] = 900
        audit['primary', 'B2', 'ONE', False] = 20
        audit['primary', 'B3', 'TWO', True] = 896
        audit['primary', 'B3', 'TWO', False] = 3
        for i in range(896):
            yield nih.Cell('ONE', 'T0', 'B2', 1 + i % 2, str(i)), False
            yield nih.Cell('TWO', 'HC', 'B3', 1, str(i)), False
        for i in range(4):
            yield nih.Cell('ONE', 'T1', 'B2', 3, str(i)), False

    monkeypatch.setattr(nih, '_linked', simulated)
    stats = nih.summary(nih.Path('.'))['primary']
    assert stats['eligible_donors'] == {'called': 1819, 'unlisted': 23}
    assert stats['eligible_single_aliquot'] == 1
    assert stats['eligible_by_visit_count'] == {1: 1, 2: 1}
    assert stats['earliest_cells'] == 1792
