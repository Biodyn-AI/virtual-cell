import numpy as np
from scripts import trajectory1065_issue as fit


def test_single_observation_conditional_mean_with_missing_gene_and_outlier():
    y = np.array([[.2],[np.nan],[5.]])
    features = fit.make(y,np.array([120]),np.array([0]),np.array([120]),np.full((2,2),.2),np.array([[.1]]))
    assert features.shape==(3,1,16) and np.isfinite(features).all()
    np.testing.assert_array_equal(features[1],0.)
    np.testing.assert_array_equal(features[:,:,8:],0.)
    np.testing.assert_allclose(features[0,0,:4],.2*2/3)
    assert features[2,0,2]<features[2,0,0]


def test_hidden_series_has_no_gene_level_influence_on_its_inputs():
    rng = np.random.default_rng(59)
    y = rng.normal(size=(8,4))
    t,g = np.array([15,40,120,120]),np.array([0,0,0,1])
    v = np.ones(4)*.03
    noise = np.eye(4)
    first = fit.task(y,t,g,v,noise,0)
    y[:,g==0] += 20
    revised = fit.task(y,t,g,v,noise,0)
    np.testing.assert_array_equal(first[0],revised[0])
    assert not np.array_equal(first[1],revised[1])


def test_gradient_matches_finite_differences_and_solution_is_stationary():
    from scipy.optimize import check_grad
    rng = np.random.default_rng(12)
    x,y = rng.normal(size=(185,16)),rng.normal(size=185)
    mass = np.full(len(y),1/len(y))
    prior = fit.start('Kiselev')
    f = fit.risk(x,y,mass,prior,1.)
    assert check_grad(lambda u:f(u)[0],lambda u:f(u)[1],prior)<1.e-6
    w = fit.solve(x,y,mass,prior,0)
    assert abs(f(w)[1]).max()<1.e-7
