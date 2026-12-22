import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_gse26264_withdrawal import concordant_probes, observed_contrast


def test_probe_assignment_requires_one_matching_entrez_and_sequence():
    names = {'GENE': {'entrez': '7', 'symbols': ['GENE', 'OLD']}}
    sequence = 'A' * 50
    platform = [{'ID': key, 'Entrez_Gene_ID': '7', 'Symbol': 'OLD', 'SEQUENCE': sequence}
                for key in ('a', 'b', 'c')]
    current = [{'ID': key, 'Gene ID': ids, 'Gene symbol': 'GENE', 'Platform_SEQUENCE': seq}
               for key, ids, seq in [('a', '7', sequence), ('b', '7 /// 8', sequence), ('c', '7', 'C' * 50)]]
    assert concordant_probes(names, platform, current)['GENE'] == []
    # A genuinely ambiguous second owner of the identical sequence excludes the sequence family.
    platform[1]['SEQUENCE'] = current[1]['Platform_SEQUENCE'] = 'T' * 50
    assert concordant_probes(names, platform, current)['GENE'] == ['a']


def test_log2_assay_orientation_and_median_across_probes():
    arrays = {'p1': ([4, 6, 8], [3, 4, 5]), 'p2': ([6, 7, 8], [5, 5, 5])}
    assert observed_contrast(arrays, ['p1', 'p2']) == 2
    assert observed_contrast(arrays, ['p1'], keep=(0, 1)) == 1.5
    with pytest.raises(ValueError, match='triplicate'):
        observed_contrast({'p': ([1, 2], [1, 2])}, ['p'])
