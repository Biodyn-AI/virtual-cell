"""Small synthetic checks for matched-time EGF contrasts."""
import math
import numpy as np
import pytest

from scripts import systems_late_reference as late


def test_annotation_consistency_and_duplicate_versions():
    names={'A':'A','OLD':'A','B':'B','C':'C'}
    entr={'1':'A','2':'B'}
    rows=[dict(ID=key, **{'Gene ID':ident,'Gene symbol':label}) for key,ident,label in [
        ('one_at','1','A'),('two_s_at','1','OLD'),('no_x_at','2','B'),
        ('three_s_at','2','B'),('four_at','1 /// 2','B'), ('five_at','2','A')]]
    assert late.probes(rows,names,entr)=={'one_at':'A','three_s_at':'B'}
    rows=[['ENSG1.2','A','','','T1'],['ENSG1.2','OLD','','','T2'],
          ['ENSG2.1','B','','','T3'],['ENSG2.2','B','','','T4'],
          ['ENSG3.1','C','','','T5'],['ENSG3.1','A','','','T6']]
    ref=late.gencode(rows,names,{'ENSG1':'A','ENSG2':'B','ENSG3':'C'})
    assert ref=={'ENSG1.2':['A',['T1','T2']]}


def test_missing_transcript_or_wrong_gene_cannot_form_complete_total():
    mapping={'X.1':['A',['tx1','tx2']],'Y.1':['B',['tx3']]}
    def item(tx,ident,gene,value):
        return [f'{tx}|{ident}|NA|NA|isoform|{gene}|','ignored','ignored','ignored',value]
    rows=[item('tx1','X.1','A','2.1'),item('tx3','Y.1','A','2'),item('tx2','X.1','A','1.4')]
    assert late.totals(rows,mapping,{'A':'A','B':'B'})=={'A':3.5}
    assert late.totals(rows[:2],mapping,{'A':'A'})=={}
    assert late.totals(rows+[rows[0]],mapping,{'A':'A'})=={}
    assert late.totals(rows+[item('extra','X.1','A','1')],mapping,{'A':'A'})=={}


def test_each_time_has_own_control_no_pseudocount():
    result=late.contrasts(np.array([[1.,3.,5.,4.,3.,8.,8.],[0.,0.,1.,1.,1.,1.,0.]]),[[2,3],[1,1]])
    np.testing.assert_allclose(result,[[1.,0.],[np.nan,np.nan]],equal_nan=True)
    with pytest.raises(ValueError):
        late.contrasts(np.ones((3,4)),[[2,3]])


def test_no_cross_mapping_of_par_y_or_alias_conflicts():
    labels={'A':'A','B':'B','OLD':'B'}
    ids={'E1':'A','E2':'B','E3':'C'}
    rows=[['E1.2','A'],['E1.2_PAR_Y','A'],['E2.1','OLD'],['E3','A']]
    assert late.count_mapping(rows,labels,ids)=={'E1.2':'A','E2.1':'B'}
    with pytest.raises(ValueError):
        late.count_mapping([['E1.2','A'],['E1.3','A']],labels,ids)


def test_wolfer_positive_probes_then_median_log_ratio():
    probe_rows={'P1':[1.,2.,3.,8.,8.,8.],'P2':[1.,1.,1.,0.,1000.,1000.],
                'P3':[1.,1.,1.,4.,4.,4.],'P4':[1.,2.,3.,-1.,3.,2.]}
    curves=late.array_response(probe_rows,{'P1':'A','P2':'A','P3':'A','P4':'B'})
    assert curves['A']==[2.]
    assert 'B' not in curves or math.isnan(curves['B'][0])


def test_measurement_free_roster_and_group_boundaries():
    entries=late.public_design({'GSE152409':{'id':['A',['t1']]},
                                'GSE14987':{'probe':'A'}, 'GSE282654':{'id':'B'}})
    assert entries['GSE152409']['lab']==entries['GSE282654']['lab']
    assert entries['GSE14987']['lab']!=entries['GSE282654']['lab']
    assert entries['GSE14987']['egf_ng_ml']==50
    assert entries['GSE152409']['genes']==['A']
    assert entries['GSE152409']['minutes']==[1440,2880]
    assert all(not set(v).intersection({'valid','log2fc','counts','observed'}) for v in entries.values())
