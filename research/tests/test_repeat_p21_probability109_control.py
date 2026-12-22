import numpy as np
from repeat_p21_probability109 import covariates
from repeat_p21_probability109_control import optical_only


def test_removing_mechanism_retains_every_other_feature_exactly():
    rng=np.random.default_rng(16);z=rng.normal(size=(15,16))
    for n in (6,10,16):
        augmented,_=covariates(z[:,:n],rng.uniform(size=(2,16)))
        np.testing.assert_equal(augmented[:,:-2],optical_only(z[:,:n]))
