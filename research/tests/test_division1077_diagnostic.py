import numpy as np
from scripts import division1077_diagnostic as d


def test_oracle_and_contributions_account_for_recording_sizes():
    pred = np.array([[.4,.1],[.5,.4],[.9,.7]])
    event = np.array([True,False,True])
    ix = np.array([0,0,1])
    counts = np.array([2,1])
    np.testing.assert_allclose(d.oracle(pred,event,ix,counts),[.26,.01])
    parts = d.contribution(*pred.T,event,ix,counts)
    truth = event.astype(float)
    expected = ((pred[:,0]-truth)**2-(pred[:,1]-truth)**2)@[.25,.25,.5]
    np.testing.assert_allclose(sum(parts),expected,atol=1.e-14)
    assert parts[0]>0>parts[1]
