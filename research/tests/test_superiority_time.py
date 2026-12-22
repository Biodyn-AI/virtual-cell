from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_time_source import panel_rows, partition, trailing
from superiority_time_fit import phase_features


def test_trailing_excludes_future():
    signal=np.arange(80,dtype=float)
    assert trailing(signal,14)==13
    signal[15:]=1e4
    assert trailing(signal,14)==13


def test_family_units_disjoint_and_repeatable():
    labels=partition(np.arange(1,145))
    assert len(labels)==144
    assert sorted(list(labels.values()).count(k) for k in set(labels.values()))==[29,36,79]
    assert labels==partition(np.arange(144,0,-1))


def test_division_censors_outcome_and_common_ancestor_counted_once():
    m={k:np.ones((2,360)) for k in ('CDK2_cyt','CDK2_nuc','p21_sampled','lineagetree')}
    m['cell_divisions']=np.zeros((2,360),int)
    m['cell_divisions'][:,177]=1
    rows=list(panel_rows(m,[6]))
    assert len(rows)==1
    assert rows[0][3][0]==.5 and np.isnan(rows[0][3][1:]).all()
    assert phase_features(rows[0][2][None,:]).shape[0]==1


def test_pack_clock_uses_no_future_and_carries_two_outputs():
    from superiority_time_replication_source import summarize, signature
    from superiority_time_replication import add_mixtures
    times=np.arange(100)/5
    readings=times.copy()
    baseline=summarize(readings,times,(8,10,12))
    fingerprint=signature(readings,times,12)
    readings[times>12]=100
    np.testing.assert_array_equal(summarize(readings,times,(8,10,12)),baseline)
    assert signature(readings,times,12)==fingerprint
    bank={'a':np.array([[2.,3.],[4.,5.]]),'b':np.array([[6.,7.],[8.,9.]])}
    full=add_mixtures(bank,{'pooled':{'a':.5,'b':.5},'horizon':[{'a':1.},{'b':1.}]})
    np.testing.assert_array_equal(full['horizon'],[[2.,7.],[4.,9.]])
    np.testing.assert_array_equal(full['pooled'],[[4.,5.],[6.,7.]])
