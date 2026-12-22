"""HGF dose contrasts must use stable gene IDs and every independently measured arm."""
from pathlib import Path
import gzip
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from score_chodosh_hgf_rna import read_registered_matrix, score_arrays


def test_shared_control_and_sensitivities():
    enrollment={'groups':{'0':['a','b','c','d'],'1':['e','f','g','h'],'3':['i','j','k','l']},
                'panels':{'all':['X','Y'],'persistent':['Y']}}
    rows={'X':dict(zip('abcdefghijkl',[1,2,3,4,3,4,5,6,4,5,6,7])),
          'Y':dict(zip('abcdefghijkl',[5]*12))}
    predictions={'1':{'nominal':{'X':4.,'Y':0.},'fitted':{'X':2.,'Y':0.}},
                 '3':{'nominal':{'X':6.,'Y':0.},'fitted':{'X':3.,'Y':0.}}}
    result=score_arrays(enrollment,rows,predictions)
    all_genes=result['primary']['panels']['all']
    assert result['primary']['observed']['1']=={'X':2.,'Y':0.}
    assert all_genes['constant']['mae']==1.25
    assert all_genes['fitted']['mae']==0
    assert all_genes['fitted']['gene_wins_vs_constant']==1
    assert all_genes['fitted']['direction_counts']=={'concordant':2,'opposite':0,'observed_neutral':2,'predicted_neutral':0}
    assert len(result['omit_one_per_arm'])==16
    expected=(4+5+6)/3-(1+2+3)/3
    assert result['omit_one_per_arm']['control4_treated1']['observed']['1']['X']==expected
    assert result['primary']['panels']['persistent']['constant']['mae']==0


def test_matrix_column_order_is_explicit_and_duplicate_targets_fail(tmp_path):
    path=tmp_path/'series.txt.gz'
    enrollment={'sample_order':['b','a'],'probe_to_symbol':{'1_at':'X'}}
    content='!series_matrix_table_begin\n"ID_REF"\t"b"\t"a"\n"1_at"\t3\t5\n"9_at"\t1\t0\n'
    with gzip.open(path,'wt') as out:
        out.write(content+'!series_matrix_table_end\n')
    assert read_registered_matrix(path,enrollment)=={'X':{'b':3.,'a':5.}}
    with gzip.open(path,'wt') as out:
        out.write(content+'"1_at"\t8\t9\n!series_matrix_table_end\n')
    with pytest.raises(ValueError,match='Duplicate'):
        read_registered_matrix(path,enrollment)
    enrollment['sample_order']=['a','b']
    with pytest.raises(ValueError,match='columns'):
        read_registered_matrix(path,enrollment)


def test_increasing_dose_rank_counts_donot_depend_on_label_sorting():
    from score_chodosh_hgf_rna import dose_ordering
    observed={'30':{'x':3.},'7.5':{'x':2.},'3':{'x':1.}}
    forecasts={'30':{'x':0.},'7.5':{'x':0.},'3':{'x':2.}}
    scored=dose_ordering(observed,forecasts,['x'])
    assert scored['pooled']=={'concordant':0,'opposite':2,'observed_neutral':0,'predicted_neutral':1}
    assert scored['highest_minus_lowest']['x']=={'measured':2.,'predicted':-2.}
