import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma_cns import source_predictions,group_source


def test_source_averages_patient_replicates_without_losing_identifiers():
    x=np.arange(12.).reshape(4,3);patients=np.array(['P1','P1','P2','P3'])
    groups,gx,gy,gb=group_source(patients,x,-x,np.array([1,1,0,1],bool))
    assert groups.tolist()==['P1','P2','P3']
    np.testing.assert_array_equal(gx[0],x[:2].mean(0));np.testing.assert_equal(gy,-gx)
    assert gb.tolist()==[True,False,True]


def test_constant_query_at_training_center_agrees_with_static_source():
    x=np.array([[0.,2.,1.],[2.,0.,1.]]);y=np.array([[1.,-2.,4.],[-1.,4.,3.]])
    forecasts=source_predictions(x,y,np.array([[1.,1.,1.]]))
    for p in forecasts.values():np.testing.assert_allclose(p[0],y.mean(0),atol=1e-10)
    moving=source_predictions(x,y,x)
    assert np.abs(moving['ridge_0.25'][0]-y[0]).sum()<np.abs(moving['ridge_16'][0]-y[0]).sum()
