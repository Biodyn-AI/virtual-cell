import numpy as np
import pytest
from scripts import citrate1091_sources as s


def test_reject_supernatant_and_unexpected_plate_type():
    assert not s.cell(949,'NK1-sup')
    assert s.cell(949,'NK1-cells') and s.cell(951,'NK1_plate5')
    with pytest.raises(ValueError):
        s.cell(951,'NK1-sup')
    with pytest.raises(ValueError):
        s.cell(949,'NK1')


def test_missing_negative_zero_and_isocitrate_are_handled():
    header=['Samples','Class','Isocitrate-13C00']+[
        f'{k}-13C0{i}' for k,n in [('lactate',4),('Malate',5),('citrate',7)] for i in range(n)]
    ids={str(i):'a' for i in range(4)}
    table=[[k,'a','999']+['1']*16 for k in ids]
    table[1][7]='NA'
    table[2][-1]='-1'
    table[3][-6:]=['0']*6
    raw=s.matrix(header,table,ids)
    keep,x,y=s.normalize(raw)
    np.testing.assert_array_equal(keep,[True,False,False,False])
    np.testing.assert_allclose(x[:,-1],[6/7])
    np.testing.assert_allclose(y,np.full((1,6),1/6))
    with pytest.raises(ValueError):
        s.matrix(header,table+[table[0]],ids)


def test_balance_by_type_then_part():
    w=s.weights(np.array([1,1,1,2]),np.array(['a','a','b','a']))
    np.testing.assert_allclose(w,[.125,.125,.25,.5])


def test_recovery_requires_all_visible_values_to_match():
    obj={'METABOLOMICS WORKBENCH':{'STUDY_ID':'ST000950','ANALYSIS_ID':'AN001559'},
         'MS_METABOLITE_DATA':{'Data':[{'Metabolite':k,'sample':'5'} for k in ['a','b']]}}
    head,rows=s.recover(obj,['Samples','Class','b'],[['sample','g','5.0']],['a','b'])
    assert head==['Samples','Class','a','b'] and rows==[['sample','g','5','5']]
    with pytest.raises(ValueError):
        s.recover(obj,['Samples','Class','b'],[['sample','g','4']],['a','b'])


def test_complete_matrix_precision_requires_roundtrip():
    obj={'METABOLOMICS WORKBENCH':{'STUDY_ID':'ST000949','ANALYSIS_ID':'AN001558'},
         'MS_METABOLITE_DATA':{'Data':[{'Metabolite':'a','sample':'0.001'}]}}
    _,rows=s.recover(obj,['Samples','Class','a'],[['sample','g','0']],['a'],949)
    assert rows[0][-1]=='0.001'
    with pytest.raises(ValueError):
        s.recover(obj,['Samples','Class','a'],[['sample','g','0.01']],['a'],949)
