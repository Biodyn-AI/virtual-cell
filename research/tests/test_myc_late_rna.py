import gzip
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_myc_late_rna import extract_tpm, cohort_fold, conditional


def abundance(lines):
    header=b'target_id\tlength\teff_length\test_counts\ttpm\n'
    return gzip.compress(header+b''.join((line+'\t100\t90\t10\t1.5\n').encode() for line in lines))


def test_tpm_requires_complete_gene_identity_and_sums_every_isoform():
    refs={'ENST1.1':'MYC-001','ENST2.1':'MYC-002'}
    rows=['ENST1.1|ENSG00000136997.15|x|y|MYC-001|MYC', 'ENST2.1|ENSG00000136997.15|x|y|MYC-002|MYC']
    assert sum(extract_tpm(abundance(rows),refs).values())==3.
    for bad in (rows[:1],rows+[rows[0]], [rows[0],rows[1].replace('MYC-002','MYC-004')]):
        with pytest.raises(ValueError):extract_tpm(abundance(bad),refs)


def test_mean_ratio_and_fixed_rna_substitution():
    assert cohort_fold([1,3],[4,8]) == 3
    assert conditional({'protein_fold':1.2,'RNA_fold':1.5},2.5)==pytest.approx(2)
    with pytest.raises(ValueError):cohort_fold([0,0],[5])


def test_normalized_arm_drifts_reconstruct_ratio_change():
    from audit_myc_rppa_arms import split_arms
    row={'PBS_1':2.,'EGF_1':2.5,'PBS_24':1.5,'EGF_24':2.5}
    response=split_arms(row,[1,24])
    assert response['log2_contrast']==[.5,1.]
    assert response['PBS_log2_change_from_1h']==[0.,-.5]
    assert response['EGF_log2_change_from_1h']==[0.,0.]


def test_release_ceiling_uses_total_mass_and_reports_unbounded_inverse():
    from bound_myc_initiation import release_bound
    x=release_bound(2.,1.,1.,50.,50.,100.,200.,100.)
    assert x['required_saturation']==pytest.approx(2./3)
    assert x['required_free_EIF4E_nM']==pytest.approx(200.)
    assert x['modeled_total_EIF4E_nM']==100.
    assert x['max_protein_fold_with_measured_total_fold']==pytest.approx(2.)
    assert release_bound(4.,1.,1.,50.,50.,100.,200.,100.)['required_free_EIF4E_nM'] is None
