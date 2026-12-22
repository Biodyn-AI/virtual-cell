import numpy as np
from scripts import systems_growth_factors_contrast as c


def test_paired_contrast():
    labels = ['visible921','hidden921','tree921','tree_intercept921']
    draws = np.array([[3.,5.,4.,5.],[2.,4.,3.,5.],[1.,2.,3.,7.]])
    z = dict(names=np.array(labels),groups=np.array(labels),winners=np.empty((1,0)),
             mae=10+draws[0],gains=draws,fixed_draws=draws,omissions=['all','one'])
    record = c.paired(z)
    assert record['neural']['limits']['0.975']==record['neural']['interval97_5']
    assert record['neural']['gain']==2 and record['tree']['gain']==1
    assert record['neural']['positive_omissions']==1 and record['tree']['positive_omissions']==1
