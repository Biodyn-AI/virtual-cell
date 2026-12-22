"""The second ligand bolus must preserve intracellular history under each volume convention."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_lyashenko_hgf import second_stimulus


def test_heterologous_addition_dilutes_free_ligand_without_erasing_bound_protein():
    state=np.array([2.,0.,7.]);names=['HGF','E','HGF_Met']
    np.testing.assert_allclose(second_stimulus(names,state,'HGF','E',1.5,.75,'added'),[1.5,1.5,7.])
    np.testing.assert_allclose(state,[2.,0.,7.])
    np.testing.assert_allclose(second_stimulus(names,state,'HGF','HGF',1.5,.75,'final'),[1.5,0.,7.])
    np.testing.assert_allclose(second_stimulus(names,state,'HGF','HGF',1.5,.75,'added'),[3.,0.,7.])
    with pytest.raises(ValueError,match='volume'):
        second_stimulus(names,state,'HGF','E',1.5,1.2,'added')


def test_point_reader_uses_trace_centers_and_clips_legend():
    from score_lyashenko_hgf import read_point
    frame=np.full((591,760,3),255,dtype=np.uint8)
    frame[99:102,75:94]=(0,0,220)
    frame[92:110,83]=(0,0,220)
    frame[202:205,75:94]=(0,0,220)
    frame[130:133,75:94]=(240,0,0)
    point=read_point(frame,83,'HGF','E')
    assert point['mean']==pytest.approx((255-100)/203)
    assert point['low']<=point['mean']<=point['high']
    assert read_point(frame,83,'HGF','HGF')['mean']==pytest.approx((255-131)/203)
    assert read_point(frame,250,'HGF','E')['mean'] is None


def test_ratio_comparison_counts_only_joint_measurements_beyond_anchor():
    from score_lyashenko_hgf import compare_shape
    a=compare_shape([2.,1.,None,.5],[4.,3.,2.,1.])
    assert a['indices']==[1,3]
    assert a['mae']==pytest.approx(.125)
    assert a['last_ratio']==pytest.approx(.25)
    assert a['flat_mae']==pytest.approx(.625)
    assert a['sign_pairs']==[3,3]
    assert compare_shape([0.,1.],[2.,3.])['mae'] is None
