import numpy as np
from repeat_p27_source import split_well, choose_wells


def test_disjoint_sorted_per_well_prospective_enrollment():
    rows=np.array([f'cell-{j}' for j in range(130)])
    x=np.arange(len(rows)*3,dtype=float).reshape(-1,3)
    ids,features,roles=split_well('A',rows,x)
    assert np.sum(roles=='calibration')==32 and np.sum(roles=='held')==96
    assert len(set(ids))==128
    perm=np.arange(len(rows))[::-1]
    out=split_well('A',rows[perm],x[perm])
    for a,b in zip((ids,features,roles),out):np.testing.assert_equal(a,b)
    assert features.shape==(128,3) and np.all((features>0)&(features<1))
    assert split_well('A',rows[:63],x[:63]) is None


def test_one_complete_well_per_plate():
    choices=choose_wells({('p2','MCF7'):{'C03','D04'},('p1','HMEC'):{'B04','B08'}})
    for plate in ('p1','p2'):
        q=[r for r in choices if r['plate']==plate]
        assert len({r['well'] for r in q})==1 and [r['field'] for r in q]==[1,2,3,4]
