"""Known-answer check of the supplementary difference of paired gains."""
import numpy as np
from scripts.systems_growth_context_contrast import contrast


def test_gain_sign_and_order():
    z = {'names':np.array(['full','blank','primary']),'mae':np.array([2.,3.,5.]),
         'groups':np.array(['all','blank','full']),'omissions':np.array(['all','date']),
         'winners':np.zeros((4,1)),'fixed_draws':np.array([[2.,1.],[2.,4.]]),
         'gains':np.array([[0.,-2.,-3.],[1.,2.,3.],[1.,2.,3.],[2.,1.,-2.]])}
    out = contrast(z,'full','blank')
    assert out['gain']==1. and out['positive_omissions']==0
    np.testing.assert_allclose(out['interval97_5'],[-1.9625,.9625])
    np.testing.assert_allclose(out['short_interval97_5'],[-.95,2.95])
