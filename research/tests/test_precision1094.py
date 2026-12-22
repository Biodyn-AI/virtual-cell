from decimal import Decimal
import numpy as np
import pytest
from scripts.precision1094 import native, changes, unique_object


def fixture():
    keys=[f'{name}-13C{i}' for name,n in [('lactate',4),('malate',5),('citrate',7)] for i in range(n)]
    obj={'METABOLOMICS WORKBENCH':dict(STUDY_ID='ST000114',ANALYSIS_ID='AN000194',VERSION='1'),
         'SUBJECT_SAMPLE_FACTORS':[{'Sample ID':'B'},{'Sample ID':'A'}],
         'MS_METABOLITE_DATA':{'Data':[dict(Metabolite=k,A=str(i),B='0') for i,k in enumerate(keys)][::-1]}}
    return obj,keys


def test_reorder_and_retain_blank():
    obj,keys=fixture()
    obj['MS_METABOLITE_DATA']['Data'][0]['B']=''
    values=native(obj,'ST000114',keys,['A','B'])
    assert list(values[0])==list(range(16))
    assert values[1,15] is None and values[1,14]==0
    assert np.isnan(values.astype(float)[1,15])


@pytest.mark.parametrize('bad',['version','analysis','dupe','missing','sample','value'])
def test_unexpected_identity_or_value(bad):
    obj,keys=fixture()
    rows=obj['MS_METABOLITE_DATA']['Data']
    if bad=='version':obj['METABOLOMICS WORKBENCH']['VERSION']='2'
    if bad=='analysis':obj['METABOLOMICS WORKBENCH']['ANALYSIS_ID']='AN005165'
    if bad=='dupe':rows.append(rows[0])
    if bad=='missing':rows.pop()
    if bad=='sample':rows[0]['C']=rows[0].pop('B')
    if bad=='value':rows[0]['A']='oops'
    with pytest.raises(ValueError):
        native(obj,'ST000114',keys,['A','B'])


def test_decimal_accounting():
    old=np.array([[Decimal('0.00'),Decimal('0'),Decimal('1'),Decimal('1.23')]])
    new=np.array([[None,Decimal('0.004'),Decimal('1.00'),Decimal('1.235')]],dtype=object)
    d=changes(old,new)
    assert d['native_missing']==d['missing_as_zero']==d['positive_as_zero']==1
    assert d['different']==2 and d['max_abs']==.005 and d['exact']==1


def test_duplicate_json_key():
    with pytest.raises(ValueError):
        unique_object([('A',1),('A',2)])


def test_unregistered_all_absent_column():
    obj,keys=fixture()
    for r in obj['MS_METABOLITE_DATA']['Data']:
        del r['B']
    with pytest.raises(ValueError):
        native(obj,'ST000114',keys,['A','B'])
    values=native(obj,'ST000114',keys,['A','B'],optional={'B'})
    assert all(v is None for v in values[1])
    obj['MS_METABOLITE_DATA']['Data'][0]['B']='0'
    with pytest.raises(ValueError):
        native(obj,'ST000114',keys,['A','B'],optional={'B'})


def test_m2_uses_condition_weights():
    from scripts.precision1094 import m2_check
    target=np.zeros((3,6))
    pred={'plain':target.copy(),'hybrid1084':target.copy(),'constrained':target.copy()}
    pred['hybrid1084'][:,1]=[.1,.1,.3]
    pred['constrained'][:,1]=[.2,.2,.1]
    result=m2_check(pred,target,np.array(['a','a','b']))
    assert result['correction_down']==2
    assert result['hybrid_bias']==pytest.approx(.2)
    assert result['hybrid_minus_plain_tv']==pytest.approx(.1)
