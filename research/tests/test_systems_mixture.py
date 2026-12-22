import numpy as np
import pytest
from scipy.stats import norm

from vhcell.systems_mixture import basis, posterior, predict


def test_exact_phase_response_and_boundaries():
    half = np.array([30.,90.])
    time = np.array([0,15,30,60,90,120],dtype=float)
    blocks = basis(half,time)
    np.testing.assert_allclose(blocks.sum(-1), 1-2**(-time/half[:,None]), atol=1e-14)
    np.testing.assert_allclose(blocks[0,:,0], [0,1-2**-.5,.5,.25,.125,.0625])
    np.testing.assert_array_equal(blocks[:,:5,2], 0.)


def test_posterior_matches_literal_single_observation_density_and_shrinkage():
    y = np.array([[.7],[-.2],[0.]])
    sigma = .17
    source = np.full((len(y),1),30.)
    half = np.array([30.,60.,90.])
    # At minute 30 the delayed basis is zero, all other models are identical.
    for null in (False,True):
        answer = posterior(y, half, source[0],source[0],np.array([[sigma**2]]),null)
        weights, values = [], []
        for prior, effect in ((.8 if null else 0.,0.),(.05,0.),(.05,.15),(.05,.5),(.05,1.5)):
            weights.append(prior*norm.pdf(y,scale=np.hypot(sigma,effect)))
            values.append(y*effect**2/(sigma**2+effect**2))
        expected = np.sum(np.multiply(values,weights),axis=0)/np.sum(weights,axis=0)
        np.testing.assert_allclose(answer,expected,rtol=0,atol=2.e-14)


def test_held_inputs_unequal_clocks_missing_rows_and_source_permutation():
    genes = np.array(['Z','Q','A','N'])
    first = (genes, np.array([10,60,120]), np.array([[1,2,1],[0.,0.,0.],
              [-1.,np.nan,-.5],[np.nan]*3]))
    second = (genes[::-1],np.array([10,120]), np.array([[np.nan,np.nan],[-2.,-1.],[0.,0.],[1,1.]]))
    times = np.array([0,15,60,120,240])
    fit = predict({'Z':45},[first,second],genes,times)
    alternate = predict({'Z':45},[second,first],genes[::-1],times)
    np.testing.assert_allclose(fit,alternate[::-1],rtol=0,atol=1.e-12)
    np.testing.assert_array_equal(fit[:,0],0.)
    np.testing.assert_array_equal(fit[:,-1],fit[:,-2])
    np.testing.assert_array_equal(fit[[1,3]],0.)
    assert fit[0,2]>0 and fit[2,2]<0
    with pytest.raises(ValueError):
        predict({},[first],np.array(['A','A']),times)
