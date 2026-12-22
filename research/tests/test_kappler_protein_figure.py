from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_kappler_protein_figure import extract_trace


def test_recovers_linear_knots_without_following_replica_dots():
    image=np.zeros((150,150),dtype=bool)
    xs=[20,65,110]
    ys=[40,70,55]
    for i in range(2):
        for x in range(xs[i],xs[i+1]+1):
            y=round(ys[i]+(ys[i+1]-ys[i])*(x-xs[i])/(xs[i+1]-xs[i]))
            image[y-1:y+2,x]=True
    for x,y in zip(xs,ys):
        image[y-9:y-6,x-1:x+2]=True
        image[y+6:y+9,x-1:x+2]=True
    found=extract_trace(image,xs,(20,110),1.,0.)
    assert np.allclose(found['center_pixel_y'],ys,atol=.25)
    assert np.allclose(found['own_T0_fold'],[1.,40/70,55/70],atol=.005)
    assert found['visible_ordinate_fold_range'][1][0]<40/70<found['visible_ordinate_fold_range'][1][1]


def test_fails_when_color_trace_is_absent():
    with pytest.raises(ValueError,match='line segment'):
        extract_trace(np.zeros((50,100),bool),[10,40,70],(0,40),1.,0.)


def test_error_range_and_counts_use_post_treatment_points_only():
    from score_kappler_protein_figure import compare_folds
    observed=dict(own_T0_fold=[1.,.5,.5],central_digitization_fold_range=[[1.,1.],[.4,.6],[.4,.6]],
                  visible_ordinate_fold_range=[[1.,1.],[.3,.75],[.3,.75]])
    comparison=compare_folds([1.,.5,1.],observed)
    assert comparison['mae_log2']==.5
    assert comparison['correct_direction']==1 and comparison['inside_visible_range']==1
    assert comparison['mae_central_digitization_range'][0]<.5<comparison['mae_central_digitization_range'][1]
    assert compare_folds([1.+2e-16,.5,1.],observed)['mae_log2']==.5
    with pytest.raises(ValueError):
        compare_folds([1.,0.,1.],observed)
    absent=compare_folds([1.,1e-9,-1e-20],observed,extinguished_receptor=True)
    assert absent['mae_log2'] is None and absent['nonpositive_post_indices']==[2]
    assert absent['mae_linear_fold']==pytest.approx(.5)
