from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_contrast_shrinkage import scale

def test_absolute_slope_is_a_weighted_median_and_ignores_zero_predictors():
    x=np.array([1.,-5.,0.,1.])
    y=np.array([.3,-1.,100.,1.])
    assert np.isclose(scale(x,y),.2)
    assert scale(np.zeros(3),np.ones(3))==0
