import numpy as np

from repeat_turnover_16h_residual_transfer import forecasts


def test_protein_residual_shrinks_toward_donor_median_and_fills_missing_genes():
    predictions=np.array([[.2,.1],[.5,.4],[.3,.5],[.9,.6]])
    donor=np.array([[.3,.5],[.6,np.nan],[.25,.25],[np.nan,np.nan]])
    names,values=forecasts(['matched/nominee','public/direct/tabicl/mean'],predictions,donor)
    assert names[0]=='candidate' and len(set(names))==len(names)
    np.testing.assert_allclose(values[:,0],[.35,.6,.325,1.0])
    np.testing.assert_allclose(values[:,names.index('w1/public/direct/tabicl/mean')],[.4,.6,.25,.8])
    np.testing.assert_allclose(values[:,names.index('w0/public/direct/tabicl/mean')],[.3,.6,.7,.8])
    np.testing.assert_allclose(values[:,names.index('donor_spectrum')],[.4,.6,.25,.4])
