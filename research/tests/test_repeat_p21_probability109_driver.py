import numpy as np
from repeat_p21_probability109 import forcing_fit,physical
from repeat_p21_probability109_driver import paired_forcing,paired_forecast


def test_individual_driver_fit_reduces_to_single_shared_driver_reference():
    rng=np.random.default_rng(550);z=rng.normal(size=(11,16));v=rng.uniform(size=16);w=rng.uniform(size=16)
    a,b=forcing_fit(z,v,w)
    row_a,row_b=paired_forcing(z,np.broadcast_to(v,z.shape),w)
    np.testing.assert_allclose(row_a,a,atol=1e-12);np.testing.assert_allclose(row_b,b,atol=1e-12)
    expected=physical(z,np.broadcast_to(v,(2,16)))['forced']
    supplied=paired_forecast(z,np.broadcast_to(v,z.shape))
    np.testing.assert_allclose(expected,supplied,atol=1e-11)
