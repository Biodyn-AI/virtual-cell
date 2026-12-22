from io import BytesIO
import tarfile

import pytest

from scripts.repeat_surface_nih_keys import (
    channel_calls, choose_hash, compatible_files, lookup, prepare, singlets, visit_key,
)


def entry(key, tag, visit='T0', batch='B3', sorted_flag='na', subject=None, pool=None):
    return {'x': key + '_' + tag, 'Pool': tag[-1] if pool is None else pool, 'Timepoint': visit,
            'Sorted': sorted_flag, 'Subject': subject or key, 'Batch': batch}


def test_hash_needs_one_high_and_one_low_call_and_uses_tag_five_not_four():
    single = (False, False, False, True)
    assert choose_hash(single, single) == 'HTO5'
    assert choose_hash(single, (False, True, False, True)) is None
    assert choose_hash((False,) * 4, single) is None
    assert choose_hash(single, (True, False, False, False)) is None
    with pytest.raises(ValueError):
        choose_hash((0, 0, 0, 8), (0, 0, 0, 9))


def test_batch_one_uses_only_unsorted_hashes_and_excludes_lane_six():
    keys = prepare([entry('ONE', 'HTO1', batch='B1', sorted_flag='N'),
                    entry('ONE', 'HTO3', batch='B1', sorted_flag='Y', pool='1'),
                    entry('TWO', 'HTO2', batch='B1', sorted_flag='N')])
    assert lookup(keys, 'B1', 2, 'SNG', 'ONE_rep,ONE_rep,0', 'HTO1') == ('ONE', 'T0')
    assert lookup(keys, 'B1', 2, 'SNG', 'ONE', 'HTO3') is None
    assert lookup(keys, 'B1', 6, 'SNG', 'TWO', 'HTO2') is None
    assert lookup(keys, 'B1', 2, 'DBL', 'ONE', 'HTO1') is None
    assert lookup(keys, 'B1', 2, 'AMB', 'ONE', 'HTO1') is None
    assert lookup(keys, 'B2', 2, 'SNG', 'TWO', 'HTO2') is None


def test_repeated_controls_visits_and_mixtures_are_never_independent():
    keys = prepare([entry('DON', 'HTO1', 'T1'), entry('DON', 'HTO3', 'T0'),
                    entry('CTL', 'HTO1', 'HC', batch='B2', subject='CTL_bc'),
                    entry('CTL', 'HTO2', 'HC', batch='B2', subject='CTL_PBMC'),
                    entry('CHI014', 'HTO3', 'HC'), entry('CHI014', 'HTO5', 'HC'),
                    entry('OTHER', 'HTO3', 'na', pool='misassigned')])
    assert len(keys) == 3
    assert lookup(keys, 'B2', 1, 'SNG', 'CTL', 'HTO1') is None
    assert lookup(keys, 'B2', 16, 'SNG', 'CTL', 'HTO2') == ('CTL', 'HC')
    assert lookup(keys, 'B2', 17, 'SNG', 'CTL', 'HTO2') is None
    assert lookup(keys, 'B3', 5, 'SNG', 'CHI014', 'HTO3') is None
    assert lookup(keys, 'B3', 5, 'SNG', 'OTHER', 'HTO3') is None
    assert lookup(keys, 'B3', 5, 'SNG', 'DON', None) is None
    assert lookup(keys, 'B3', 5, 'SNG', 'DON', 'HTO1') == ('DON', 'T1')
    assert lookup(keys, 'B3', 5, 'SNG', 'DON', 'HTO3') == ('DON', 'T0')
    assert visit_key(keys)['DON'] == ('B3', 'DON', 'HTO3')


def test_ambiguous_mappings_fail_instead_of_guessing():
    for rows in ([entry('ONE', 'HTO2'), entry('ONE', 'HTO2', 'T1')],
                 [entry('ONE', 'HTO1'), entry('ONE', 'HTO2')],
                 [entry('ONE', 'HTO1'), entry('ONE', 'HTO2', 'HC')],
                 [entry('ONE', 'HTO2', subject='TWO')],
                 [entry('ONE', 'HTO2', pool='1')],
                 [entry('ONE', 'HTO2', 'HC', batch='B2', subject='ONE_bc')]):
        with pytest.raises(ValueError):
            prepare(rows)


def test_compatible_file_list_uses_only_properly_padded_unsorted_csp_lanes():
    rows = [f'GSM{n}_B1_10xlane{n}_CSP_filtered_feature_bc_matrix.h5' for n in range(1, 9)]
    rows += [f'GSM{b}{n}_B{b}_10xlane{n:02}_CSP_filtered_feature_bc_matrix.h5'
             for b in (2, 3) for n in range(1, 25)]
    rows += [rows[0].replace('CSP', 'RNA')]
    matches = compatible_files(rows)
    assert len(matches) == 39
    assert matches['B1', 1] == rows[0]
    assert ('B1', 6) not in matches and ('B3', 18) not in matches
    with pytest.raises(ValueError):
        compatible_files(rows[1:])
    with pytest.raises(ValueError):
        compatible_files(rows + [rows[0]])


def test_lane_metadata_uses_only_two_matching_singlet_assignments_and_local_barcodes():
    header = b'BARCODE\tDROPLET.TYPE\tBEST.GUESS\n'
    one = b'AAAAAAAAAAAAAAAA-1\tSNG\tAAA_01,AAA_01,0\n'
    two = b'CCCCCCCCCCCCCCCC-1\tSNG\tBBB,BBB,0\n'
    mixed = b'GGGGGGGGGGGGGGGG-1\tDBL\tAAA_01,BBB,0.5\n'
    channel = singlets(BytesIO(header + one + two + mixed), {'AAA', 'BBB'})
    assert channel == {'AAAAAAAAAAAAAAAA-1': 'AAA', 'CCCCCCCCCCCCCCCC-1': 'BBB'}
    for bad in (one, one + two + one, one + two.replace(b'BBB,BBB', b'BBB,AAA'),
                one + two + mixed.replace(b'DBL\tAAA_01,BBB', b'SNG\tAAA_02,AAA_02')):
        with pytest.raises(ValueError):
            singlets(BytesIO(header + bad), {'AAA', 'BBB'})


def test_streamed_batches_keep_reused_barcodes_separate_and_require_a_complete_inventory(tmp_path, monkeypatch):
    keys = prepare([entry('ONE', 'HTO1', batch='B2'), entry('TWO', 'HTO1', batch='B3')])
    monkeypatch.setattr('scripts.repeat_surface_nih_keys.LANES', {'B2': [1], 'B3': [1]})
    path = tmp_path / 'demux.tar.gz'

    def save(batches):
        with tarfile.open(path, 'w:gz') as out:
            for batch, donor in batches:
                body = ('BARCODE\tDROPLET.TYPE\tBEST.GUESS\n'
                        f'AAAAAAAAAAAAAAAA-1\tSNG\t{donor},{donor},0\n'
                        'CCCCCCCCCCCCCCCC-1\tSNG\tCHI014,CHI014,0\n').encode()
                member = tarfile.TarInfo(f'subdir/{batch}_10xlane01_demuxed.best')
                member.size = len(body)
                out.addfile(member, BytesIO(body))

    save([('B2', 'ONE'), ('B3', 'TWO')])
    channels = dict(channel_calls(path, keys))
    for batch, token in [('B2', 'ONE'), ('B3', 'TWO')]:
        donor = channels[batch, 1]['AAAAAAAAAAAAAAAA-1']
        assert lookup(keys, batch, 1, 'SNG', donor, 'HTO1') == (token, 'T0')
    save([('B2', 'ONE')])
    with pytest.raises(ValueError, match='Incomplete'):
        dict(channel_calls(path, keys))
