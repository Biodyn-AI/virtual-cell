from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
def test_outside_readout_axis_preserves_all_downstream_means():
    from competitive_wtc11_quantile import absolute
    fitted=dict(genes=np.array(["A","B"]),control=np.array([1.,2.]),center=np.array([.8,1.8]),gain=.5,
                intercept=np.array([.8,1.8]),signed=np.array([.5,.2]),common=np.zeros(2),location=0.,scale=1.,retention=.2)
    z=np.ones((2,2))
    actual=absolute(fitted,z,["A","C"])
    np.testing.assert_allclose(actual,[[.2,1.9],[1.05,1.9]],atol=1e-6)
