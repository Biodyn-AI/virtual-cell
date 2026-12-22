"""Test the distinction between known splice paths and spanning the coding ends."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_dusp6_long_reads as audit


def test_reference_blocks_ignore_clips_and_insertions_and_keep_real_intron():
    assert audit.blocks(80, [(4, 3), (0, 10), (1, 2), (0, 10), (3, 40), (0, 60)]) == [(80, 100), (140, 200)]


def test_matching_splice_path_can_truncate_the_start_of_coding_sequence():
    ref = {'exons': [(70, 100), (140, 210)], 'cds': (85, 192), 'aa': 29}
    assert audit.support([(80, 100), (140, 200)], ref) == (True, True)
    assert audit.support([(80, 100), (140, 185)], ref) == (True, False)
    assert audit.support([(80, 105), (140, 200)], ref) == (False, False)


def test_noncoding_transcript_cannot_support_a_protein_coding_span():
    ref = {'exons': [(70, 100), (140, 210)], 'cds': (82, 82), 'aa': None}
    assert audit.support([(80, 100), (140, 200)], ref) == (True, False)


def test_quantification_includes_all_talon_classes_and_known_zeroes():
    header = 'annot_gene_id\tannot_gene_name\tannot_transcript_id\ttranscript_novelty\tISM_subtype\tn_exons\tlength\trep1ENCSR813UIT\n'
    rows = [
        ['ENSG00000139318.7', 'DUSP6', 'ENST00000279488.7', 'Known', 'None', '3', '4400', '4'],
        ['ENSG00000139318.7', 'DUSP6', 'localx', 'ISM', 'Prefix', '2', '1234', '3'],
        ['ENSG00001', 'OTHER', 'test', 'Known', 'None', '1', '80', '1']]
    raw = (header + ''.join('\t'.join(r) + '\n' for r in rows)).encode()
    summary = audit.target_rows(raw, 1)
    assert summary['total_assigned'] == 7
    assert summary['by_reference']['ENST00000279488.7'] == 4
    assert summary['by_reference']['ENST00000547291.1'] == 0
    assert summary['unresolved'] == 3
    with pytest.raises(ValueError, match='TARGET_MAPPING'):
        audit.target_rows(raw.replace(b'DUSP6', b'DUSP7'), 1)
