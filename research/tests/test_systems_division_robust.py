import numpy as np
from scipy.special import logsumexp
from scripts import systems_division_robust as m


def test_regret_matches_individual_rows_and_finite_differences():
    rng = np.random.default_rng(349)
    x,y,f,h = rng.normal(size=(24,4))*.2,rng.normal(size=24),np.arange(24)%4,np.repeat([24,36],12)
    coef = np.array([-.03,.01,.004,-.15])
    for mode in ('joint','average','recording','site','cool','warm'):
        def direct(beta):
            group = []
            for ix in m.groups(f,h,mode):
                err = (x[ix]@beta-y[ix])**2-y[ix]**2
                group.append(1000*err.mean())
            t = {'cool':.25,'warm':4.}.get(mode,1.)
            value = (np.mean(group) if mode=='average'
                     else t*(logsumexp(np.array(group)/t)-np.log(len(group))))
            return value+.05*(beta@beta)
        summary = m.summarize(x,y,f,h,mode)
        value,grad = m.objective(coef,[summary],mode)
        np.testing.assert_allclose(value,direct(coef),atol=1.e-12)
        numeric = [(direct(coef+e)-direct(coef-e))/2.e-6 for e in np.eye(4)*1.e-6]
        np.testing.assert_allclose(grad,numeric,atol=1.e-7)


def test_pooled_mean_matches_ridge_and_robust_protects_smaller_group():
    x,y = np.ones((100,1)),np.r_[-.2,np.full(99,.1)]
    f,h = np.r_[0,np.ones(99)],np.full(100,24)
    params = []
    for mode in ('site','average','joint'):
        beta,err = m.fit([m.summarize(x,y,f,h,mode)],mode)
        params.append(beta[0])
        assert err<1.e-6
    np.testing.assert_allclose(params[:2],[y.mean()/1.00005,-.05/1.00005],atol=1.e-9)
    assert abs(params[2])<.01


def test_every_eligible_cell_once():
    for k,n in [('joint',5),('site',1),('recording',3)]:
        ix = m.groups(np.array([1,1,1,2,2,4]),np.array([24,26,38,36,32,28]),k)
        assert len(ix)==n
        np.testing.assert_equal(np.sort(np.concatenate(ix)),np.arange(6))
