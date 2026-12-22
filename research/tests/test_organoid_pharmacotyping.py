from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_pharmacotyping import percentiles, forecast_bank, source_table


def test_percentiles_keep_missing_ties_and_units():
    v=np.array([.1,np.nan,.3,.3,.4])
    a=percentiles(v)
    assert np.allclose(a[[0,2,3,4]],[.125,.5,.5,.875])
    assert np.isnan(a[1])
    np.testing.assert_allclose(a,percentiles(np.exp(v)),equal_nan=True)


def test_pooled_model_recovers_opposite_pilot_weights():
    gen=np.random.default_rng(42)
    x=gen.uniform(size=(60,2))
    y=np.column_stack([x[:,0],x[:,1],x.mean(1)])
    q=np.array([[.2,.8],[.8,.2]])
    bank=forecast_bank(x,y,q,.00001)
    np.testing.assert_allclose(bank['pooled_drug_ridge'],[[.2,.8,.5],[.8,.2,.5]],atol=.002)
    assert np.all(bank['constant']==.5)
