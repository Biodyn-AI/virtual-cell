"""951. Constant departures, grid orientation, and sealing the input split."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_geometry as model


def test_constant_residual():
    x = np.array([[[100.,90,50],[100.,80.,-5.]],[[90.,85.,60.],[100,91.,75]],
                  [[80.,70.,40.],[102.,98.,85.]]])
    y = model.independent(x)+3.
    expected = model.independent(x)[:,1,1]
    bank = model.local(x,y,x,expected)
    np.testing.assert_allclose(bank[:,:,[0,2]],3.,atol=1.e-11)
    np.testing.assert_allclose(bank[:,:,[1,3,*range(5,19)]],0.,atol=1.e-11)
    np.testing.assert_allclose(bank[:,:,4],np.log(4.))


def test_center_unchanged_under_new_training_neighbors():
    rng = np.random.default_rng(951)
    x = rng.uniform(-20.,120.,(12,2,3))
    y = rng.normal(40,12,(12,3,3))
    bank = model.local(x,y,x,np.zeros(12))
    y[:,2,1] += x[:,1,1]
    different = model.local(x,y,x,np.zeros(12))
    np.testing.assert_array_equal(bank[0],different[0])
    np.testing.assert_allclose(bank[2,:,:7],different[2,:,:7],atol=1.e-10)
    assert np.max(abs(bank[-1,:,2]-different[-1,:,2]))>.05


def test_check_history_ids_and_center():
    ids = np.arange(27).reshape(3,3,3)
    wells = ['r0','r1','r2','r3','center','r4','r5','r6','r7']
    rows = pd.DataFrame(ids.reshape(-1,9),columns=wells).iloc[[2,0]]
    packet = dict(ids=ids,growth=ids/3.)
    y = np.array([22.,4.])/3.
    np.testing.assert_array_equal(model.select(rows,packet,y),packet['growth'][[2,0]])
    with pytest.raises(AssertionError):
        model.select(rows,packet,y+1)
    with pytest.raises(AssertionError):
        model.select(rows.assign(r0=0),packet,y)
