import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_fit import blend,shrink_forecasts


def test_historical_only_blend_recovers_a_predictive_component():
    rng=np.random.default_rng(7);truth=rng.normal(size=(11,15));other=truth+1
    future=np.stack([truth[:3]+2,other[:3]+2])
    fitted=blend(np.stack([truth,other]),truth,future)
    np.testing.assert_allclose(fitted['pooled'],future[0],atol=.001)
    np.testing.assert_allclose(fitted['quartiles'],future[0],atol=.001)


def test_native_calibration_uses_disjoint_fold_outputs():
    x=np.arange(20.,dtype=float).reshape(10,2);y=x-8;fold=np.arange(10)%2
    o,q=shrink_forecasts(x,x,x[:3],y,fold)
    np.testing.assert_allclose(o['offset'],y);np.testing.assert_allclose(q['offset'],y[:3])
