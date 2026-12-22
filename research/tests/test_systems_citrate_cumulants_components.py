"""The diagnostic changes one measurement at a time without altering held forecasts."""
import numpy as np
from scripts import systems_citrate_cumulants_components as m


def test_separated_components_equal_explicit_counterfactual_profiles():
    observed = np.array([[.4,.15,.45],[.8,.1,.1]])
    p = np.array([[.6,.6,0.],[.2,.7,.56]])
    q = np.array([[[1.,0.],[.25,.75],[.5,.5]],[[.5,.5],[.6,.4],[0.,1.]]])
    total,shape,amount = m.separate(observed,p,q)
    def distance(x,y):
        return .5*abs(x-y).sum()
    def combine(x,y):
        return np.r_[1-x,x*y]
    for i,truth in enumerate(observed):
        for j in range(p.shape[1]):
            actual = 1.-truth[0]
            alternatives = (combine(p[i,j],q[i,j]),combine(actual,q[i,j]),combine(p[i,j],truth[1:]/actual))
            for expected,loss in zip(alternatives,(total,shape,amount),strict=True):
                np.testing.assert_allclose(distance(truth,expected),loss[i,j],atol=1.e-14)
    assert shape[0,2]>0 and total[0,2]<amount[0,2]+shape[0,2]


def test_hidden_outcome_absent_from_all_generator_predictions():
    rng = np.random.default_rng(907)
    n = 6
    measured = [rng.dirichlet(np.ones(c),n) for c in (4,5,6,4,5,6)]
    ref = [rng.dirichlet(np.ones(c),n) for c in (4,5,6,4,5,6)]
    def predict():
        a = np.column_stack([*measured[:2],np.full(n,.8),*measured[2:]])
        b = np.column_stack([*ref[:2],np.full(n,.8),*ref[2:]])
        packet = np.column_stack([a,a-b,np.full((n,6),.2/6)])
        ctx = m.model.prior.contexts(packet,[],a.shape[1])
        return m.generators(ctx,np.arange(n)//2)
    before = predict()
    measured[1] = rng.dirichlet(np.ones(5),n)
    after = predict()
    np.testing.assert_allclose(before[:,1],after[:,1],rtol=0.,atol=1.e-14)
    np.testing.assert_allclose(after.sum(3),1.,atol=1.e-13)
