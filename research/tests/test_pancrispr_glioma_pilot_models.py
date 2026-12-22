import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from pancrispr_glioma_pilot_models import quantile_transfer,supported_targets


def test_pilot_calibration_uses_only_training_donors_in_each_gene():
    train=np.array([[0,10],[2,11],[4,12]],float)
    broad=np.array([[0,-8],[5,-4],[10,0]],float)
    query=np.array([[-10,20],[2,11],[3,10]],float)
    q=quantile_transfer(train,broad,query)
    np.testing.assert_array_equal(q,[[0,0],[5,-4],[7.5,-8]])


def test_forests_only_qualify_when_every_used_landmark_is_observed():
    source=['A','B','C','D']
    ix=np.array([[0,2,-1],[0,1,-1],[2,3,-1]])
    assert supported_targets(source,ix,{'A','C'}).tolist()==[True,False,False]
