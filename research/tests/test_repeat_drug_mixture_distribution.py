import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import multivariate_normal
from repeat_drug_dose import hill_basis
from repeat_drug_mixture_distribution import cdf_at, quantiles_at
from repeat_drug_predictive_width import hill_predictive_components, hill_predictive_moments


def test_single_shape_matches_conditional_multivariate_gaussian():
    h = np.array([.95, .82, .64, .29, .11])
    y = np.array([1.13, .78, .29, .25])
    design = np.column_stack((1-h, h))
    cov = design @ np.diag([.65**2, .13**2]) @ design.T + .12**2*np.eye(5)
    obs = [0, 1, 3, 4]
    cross = cov[2, obs]
    p = cov[np.ix_(obs, obs)]
    mean = h[2] + cross @ np.linalg.solve(p, y-h[obs])
    width = np.sqrt(cov[2,2] - cross @ np.linalg.solve(p, cross))
    weights, centers, variance, _ = hill_predictive_components(h[None,None], y[None], [.12])
    probs = np.array([[.001, .05, .25, .5, .75, .95, .999]])
    quantiles = quantiles_at(probs, weights, centers, variance)
    np.testing.assert_allclose(quantiles[0], mean + width * ndtri(probs[0]), atol=1e-10)
    np.testing.assert_allclose(cdf_at(np.array([.78]), weights, centers, variance), ndtr((.78-mean)/width))


def test_different_shapes_match_direct_gaussian_density_weights_and_moments():
    h = hill_basis(np.array([[0, .22, .45, .72, 1.]]))[:, [1,54,112]]
    y = np.array([[1.1, .9, .18, .19]])
    weights, centers, var, _ = hill_predictive_components(h, y, [.05,.20])
    evidence=[]
    for noise in [.05,.20]:
        for shape in h[0]:
            design=np.column_stack([1-shape,shape])[[0,1,3,4]]
            covariance=design@np.diag([.65**2,.13**2])@design.T + noise**2*np.eye(4)
            evidence.append(multivariate_normal.pdf(y[0],mean=design[:,1],cov=covariance))
    np.testing.assert_allclose(weights[0],np.array(evidence)/sum(evidence),rtol=1e-11)
    moments=hill_predictive_moments(h,y,[.05,.20])
    np.testing.assert_allclose(weights@np.ones(weights.shape[1]),1.)
    np.testing.assert_allclose(np.sum(weights*centers,axis=1),moments[:,0])
    levels=np.array([[.025,.15,.4,.7,.95,.975]])
    values=quantiles_at(levels,weights,centers,var)
    np.testing.assert_allclose([cdf_at(col,weights,centers,var)[0] for col in values.T],levels[0],atol=1e-10)


def test_safeguard_for_sharp_drop_in_neighboring_wells():
    doses = np.array([[0, .2664858399636731, .5344618562881057, .73524599878156, 1]])
    viability = np.array([[1.1536955294035103, 1.001765752826303, .124097420838853, .08211749136359518]])
    components = hill_predictive_components(hill_basis(doses), viability)[:3]
    requested = np.array([[.4875653024047506]])
    prediction = quantiles_at(requested, *components)
    np.testing.assert_allclose(cdf_at(prediction[:, 0], *components), requested[:, 0], atol=1e-10)
