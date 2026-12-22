"""Small strict schema checks independent of earlier interventions."""
import numpy as np
import pytest
from scipy import sparse
from scripts.systems_atlas import identifier_view, compare_original, chromosome, layer_summary


def test_identifiers_and_species():
    records=[['e1','R-HSA-1','url','title','TAS','Homo sapiens'],
             ['e1','R-HSA-1','url','title','TAS','Homo sapiens'],
             ['e1.2','R-HSA-2','url','title 2','TAS','Homo sapiens']]
    matrix,stats=identifier_view(records,{'e1':0},2,{'R-HSA-1':0,'R-HSA-2':1})
    assert matrix.nnz==1 and matrix[0,0]==1
    assert stats['unmapped_rows']==1 and stats['mapped_rows']==2
    with pytest.raises(ValueError):
        identifier_view(records+[records[0][:-1]+['Other']],{'e1':0},2,{'R-HSA-1':0,'R-HSA-2':1})


def test_original_defaults_are_only_for_verification():
    rows=[dict(gene='A',delay_min='10',rna_half_min='240',protein_half_min='1440',
               mass_fraction='0',span_known='False',rna_measured='False',protein_measured='False'),
          dict(gene='B',delay_min='100',rna_half_min='300',protein_half_min='1440',
               mass_fraction='1',span_known='True',rna_measured='True',protein_measured='True')]
    arr=lambda x:np.array([np.nan,x])
    meta=dict(genes=np.array(['A','B']),modeled=np.array([True,True]),span_bp=arr(196000.),
              delay_min=arr(100.),rna_half_min=arr(300.),protein_half_min=arr(1440.),demand=arr(12.))
    compare_original(meta,rows)
    assert np.isnan(meta['rna_half_min'][0])
    with pytest.raises(ValueError):
        compare_original(meta,[rows[0],rows[1]|{'protein_measured':'False'}])
    assert chromosome('12p12')=='12'
    assert chromosome('Yq11')=='Y'
    assert chromosome('not on reference assembly')=='unplaced'


def test_coverage_excludes_self_and_duplicate_sets():
    m=sparse.csr_matrix([[1,1,1,0],[1,1,0,0],[0,0,0,0]])
    layers={'test':m}
    meta={'modeled':np.array([True,False,False])}
    stats=layer_summary('test','t',layers,meta,np.ones(4,bool),100)
    assert stats['reachable_outside']==1
    np.testing.assert_array_equal(meta['t_use'],[True,False,False,False])
    assert layers['test_shuffle'].shape==m.shape
