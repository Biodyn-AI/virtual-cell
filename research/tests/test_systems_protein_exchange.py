import numpy as np
import pytest
import torch

from scripts import systems_protein_exchange as ex


def test_disjoint_references():
    x = np.arange(384*5).reshape(-1,5)
    y = np.arange(256*6).reshape(-1,6)
    ids = np.arange(384)
    arms = ex.panels(x,y,ids)
    for i,(z,r) in enumerate(arms):
        reference = slice(128*i,128*(i+1))
        expected = np.vstack([x[reference],x[256:]])
        torch.testing.assert_close(z,ex.twins.features(torch.tensor(expected[None],dtype=torch.float32))[0])
        np.testing.assert_array_equal(r,y[reference])
    # Using B should have no effect on A, even through normalization.
    x[128:256] = 900
    y[128:] = 400
    again = ex.panels(x,y,ids)
    torch.testing.assert_close(arms[0][0],again[0][0])
    assert not torch.equal(arms[1][0],again[1][0])
    ids[3] = ids[-1]
    with pytest.raises(ValueError):
        ex.panels(x,y,ids)


def test_separate_risk_and_disagreement():
    target = np.full((2,6),.5)
    forecast = np.empty((4,2,2,6))
    forecast[:,0] = .25
    forecast[:,1] = .75
    forecast[0,1] = .25
    score = ex.components(forecast,target)
    assert score.shape==(4,5,7)
    np.testing.assert_allclose(score[0,:,0],[.0625,.0625,0,.0625,.0625])
    np.testing.assert_allclose(score[1,:,0],[.0625,0,.0625,.0625,.0625])
    np.testing.assert_allclose(score[:,:,0],score[:,:,1:].mean(-1))
    np.testing.assert_allclose(score,ex.components(forecast[:,::-1],target)[:,[0,1,2,4,3]])


def test_paired_estimates_and_omissions():
    values = np.array([[1.,2.],[3.,5.],[4.,20.]])
    indices = np.array([[0,1,2],[0,0,1],[2,2,1],[1,1,1]])
    draws = ex.summary(values,ex.weights(indices))
    resampled = values[indices].mean(1)
    np.testing.assert_allclose(draws['gain'],[19/3,100*19/27])
    for key,p in zip(('95','97.5','99.375'),(.025,.0125,.003125)):
        lower = np.quantile(resampled[:,1]-resampled[:,0],[p,1-p])
        np.testing.assert_allclose(np.asarray(draws[key])[:,0],lower)
    np.testing.assert_allclose(np.array(draws['omit'])[:,0],[9,8.5,1.5])
    assert ex.supported(draws)
    draws['omit'][0][0] = 0
    assert not ex.supported(draws)
