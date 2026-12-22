"""Guard replicate pairing, quantification scale, and peptide evidence counting."""
import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_myc_assay_contexts import paired_log2, inspect_identifications


def test_paired_estimates_keep_the_original_batches_and_marginal_medians():
    summary = paired_log2({'A': 2, 'B': 1, 'C': 3}, {'C': 0, 'A': -1, 'B': 1})
    assert summary['paired_fold'] == {'A': 8, 'B': 1, 'C': 8}
    assert summary['fold_from_arm_medians'] == 4
    assert summary['lowest_EGF_over_highest_vehicle'] == 1
    with pytest.raises(ValueError, match='replicate'):
        paired_log2({'A': 1}, {'B': 2})


def test_identifications_find_indistinguishable_peptides_without_a_target_accession(tmp_path):
    path = tmp_path / 'test.mzid.gz'
    with gzip.open(path, 'wt') as out:
        out.write('<MzIdentML xmlns="test"><DBSequence accession="QOTHER"/>'
                  '<Peptide><PeptideSequence>AHLIKS</PeptideSequence></Peptide>'
                  '<Peptide><PeptideSequence>OTHER</PeptideSequence></Peptide></MzIdentML>')
    summary = inspect_identifications(path, 'RRAHL LKSA'.replace(' ', ''))
    assert summary['MYC_accessions'] == []
    assert summary['MYC_matching_peptides'] == ['AHLIKS']
    assert summary['distinct_peptide_sequences'] == 2


def test_image_wells_collapse_within_a_batch_before_comparing_arms():
    from audit_myc_assay_contexts import image_folds
    wells = [
        {'batch': 'A', 'arm': 'EGF', 'count': 12},
        {'batch': 'A', 'arm': 'PBS', 'count': 2},
        {'batch': 'A', 'arm': 'PBS', 'count': 4},
    ]
    assert image_folds(wells, 'batch', 'arm', 'count', ['A'])['A'] == {
        'EGF_median': 12, 'PBS_median': 3, 'EGF_wells': 1, 'PBS_wells': 2, 'fold': 4}
