import numpy as np
from scripts import systems_growth_susceptibility_contrast as c


def test_support_metrics():
    features = np.zeros((4,20))
    features[:3,18] = [3.,9.,8.]
    features[:3,4] = [-10.,0.,3.]
    features[:3,7] = [10.,14.,2.]
    features[:3,10] = [11.,8.,1.]
    s = c.sensitivity(features,np.array([1.,2.,-3.,0.]))
    assert s['unsupported']==1 and s['lines']==8 and s['shift']==3
    assert s['loo_improvement']==1 and s['supported_adjustment']==2
    assert s['missing_adjustment_max']==0


def test_paired_contrast():
    labels = ['visible897','hidden897','tree897','tree_location897']
    draws = np.array([[3.,5.,4.,5.],[2.,4.,3.,5.],[1.,2.,3.,7.]])
    z = dict(names=np.array(labels),groups=np.array(labels),winners=np.empty((1,0)),
             mae=10+draws[0],gains=draws,fixed_draws=draws,omissions=['all','one'])
    record = c.paired(z)
    assert record['neural']['gain']==2 and record['tree']['gain']==1
    assert record['neural']['positive_omissions']==1 and record['tree']['positive_omissions']==1
