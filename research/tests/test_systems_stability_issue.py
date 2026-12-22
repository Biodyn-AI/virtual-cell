"""Study 634 source column, overlap and transfer safeguards."""
import numpy as np
import pytest
from scripts.systems_stability import columns, transfer, source_identity, paired


def test_standard_column_only_and_units():
    druid=[['','std','no_1','no_2','no_4','no_8','no_12','no_24','only3'],['A','2',*['50']*7]]
    block=columns(druid,'HEK293_DRUID',['A','B'])[0]
    np.testing.assert_array_equal(block,[[120.,np.nan]])
    raw=[['MCF7_RNA half-life (min) rep1','MCF7_RNA half-life (min) rep2'],['A','40','45']]
    np.testing.assert_array_equal(columns(raw,'MCF7',['A','B'])[0],[[40.,np.nan],[45.,np.nan]])
    with pytest.raises(ValueError):
        columns(raw,'HEK293',['A','B'])
    with pytest.raises(ValueError):
        columns([['','no_1','std']],'HEK293_DRUID',['A','B'])


def test_wrong_program_and_nonmatching_public_series():
    raw=['!Series_geo_accession = GSE49831','!Series_pubmed_id = 24417896',
         '!Series_relation = BioProject: https://www.ncbi.nlm.nih.gov/bioproject/PRJNA215685']
    assert source_identity(raw,'GSE49831')=='PRJNA215685'
    with pytest.raises(ValueError):
        source_identity(raw,'GSE233546')
    with pytest.raises(ValueError):
        source_identity(raw,'GSE69822')
    with pytest.raises(ValueError):
        source_identity(raw+['!Series_geo_accession = GSE69822'],'GSE49831')


def test_conflict_rows_and_rescaling_have_no_native_dependence():
    m=dict(genes=np.array(['a','b','c','d','e']),modeled=np.zeros(5,bool),
           pathway_reachable=np.zeros(5,bool),gpr_reachable=np.zeros(5,bool),
           basal=np.zeros((5,3)),span_bp=np.arange(1.,6.),rna_half_min=np.array([11.,np.nan,25.,np.nan,np.nan]))
    raw=np.full((5,3,2),60.)
    raw[4,0,:]=[1.,4.]
    raw[4,1:,:]=np.nan
    one=transfer(m,raw,{'b'})
    assert np.isnan(one['external_min'][1]) and np.isfinite(one['exact_only_min'][1])
    assert np.isnan(one['rna_half_min'][4]) and one['rna_half_min'][0]==11.
    assert one['rna_shuffle_min'][0]==11.
    m['rna_half_min']=np.repeat(900.,5)
    two=transfer(m,raw,{'b'})
    np.testing.assert_array_equal(one['external_min'],two['external_min'])
    np.testing.assert_array_equal(two['rna_half_min'],m['rna_half_min'])


def test_paired_uses_only_joint_finite_positives():
    agreement=paired(np.array([1.,2.,4.,0.,np.nan]),np.array([2.,8.,16.,1.,3.]))
    assert agreement['n']==3 and agreement['rho']==1.
    assert agreement['over_3fold']==2
