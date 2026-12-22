from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_batch_transfer import affine, mixed_forecast

def test_affine_degenerate_source_returns_calibration_level():
    assert np.allclose(affine(np.ones(6),np.array([2,4,2,4,2,4]),np.ones((2,6))),3.)

def test_observed_calibration_family_predicts_the_new_sample():
    x=np.arange(40.)/10; y=np.sin(x)*2
    experts={'a':np.stack([y,y+2]),'bad':np.stack([x,x])}
    pred=mixed_forecast(experts,y,np.arange(40)%4,np.ones(40,bool))
    assert np.abs(pred[1]-(y+2)).mean()<.03
