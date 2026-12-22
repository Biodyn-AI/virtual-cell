import numpy as np
from scipy.special import ndtr
from scipy.stats import multivariate_t

from vhcell import systems_pulse as p
from vhcell.systems_triangulation import Source


HISTORY = np.array([[0,0.,0.],[8,1.,2.],[30,1.,1.],[90,.2,.3],[180,.1,.2]])
TIMES = np.array([0,5,20,45,90,120])


def test_rest_is_exact_and_promoters_conserve_mass():
    quiet = HISTORY.copy()
    quiet[:,1:] = 0.
    state = p.activation(HISTORY,120,1.,'response')
    assert state.shape == (120,256)
    assert np.all((state>=0)&(state<=1))
    for variant in ('response','recovery','immediate','noiseless_clock'):
        y = p.simulations(quiet,TIMES,[[2.,120.],[120.,60.]],variant)
        assert y.shape == (2,257,len(TIMES))
        np.testing.assert_allclose(y,0.,atol=2e-14)
    rest = p.simulations(HISTORY,TIMES,[[4.,240.]],'response')
    np.testing.assert_array_equal(rest[:,:,0],0.)
    np.testing.assert_array_equal(rest[:,0],0.)
    sign = np.where(p.points()[:,6]>=.5,1,-1)
    assert (rest[0,1:,-1]*sign>0).all()


def test_exponential_decay_solution_and_numerical_refinement():
    # A two-fold rise in degradation at unchanged synthesis moves toward 1/2.
    np.testing.assert_allclose(p.evolve(1.,1.,2.,np.log(2)/60,60),.625)
    np.testing.assert_allclose(p.evolve(1.,4.,1.,np.log(2)/60,60),2.5)
    y = [p.simulations(HISTORY,TIMES,[[4.,120.],[16.,240.]],'response',h) for h in (1.,.5,.25)]
    coarse,fine = [np.max(abs(a-b)) for a,b in zip(y,y[1:])]
    assert coarse<.08 and fine<.65*coarse
    for variant in ('recovery','immediate','step','noiseless_clock'):
        assert np.max(abs(p.simulations(HISTORY,TIMES,[[4.,120.],[16.,240.]],variant)-y[0]))>.01


def test_restricted_observation_likelihood_is_exact():
    times = np.array([10,20,40])
    y = np.array([[.2,np.nan,.3],[np.nan]*3,[.3,.7,.84]])
    g = np.array([.5,.7,1.])
    cov = np.tile(.005+np.eye(3)*.008,(3,1,1))
    curves = np.random.default_rng(42).normal(size=(3,5,3))
    scores = p.evidence(Source(times,y,cov,g),curves,False)
    np.testing.assert_equal(scores[1],0.)
    for j in (0,2):
        valid = np.isfinite(y[j])
        c = (cov[j]/g[j]**2+.04**2*(1+np.eye(3)))[np.ix_(valid,valid)]
        expected = multivariate_t.logpdf((y[j]/g[j]-curves[j])[:,valid],shape=c,df=5)
        np.testing.assert_allclose(scores[j]-scores[j,0],expected-expected[0],atol=1.e-10)


def test_posterior_normalizes_by_type_and_has_identifiable_controls():
    groups = p.classes()
    assert np.bincount(groups).tolist()==[1,128,64,64]
    examples = np.zeros((8,257))
    w = p.posterior(examples,groups,'response')
    np.testing.assert_allclose(w.sum(axis=1),1.)
    for k in range(4):
        np.testing.assert_allclose(w[:,groups==k].sum(1),.25)
    examples[:,groups==2] = 50.
    weights = p.posterior(examples,groups,'synthesis')
    np.testing.assert_array_equal(weights[:,groups>=2],0.)
    strong = p.posterior(examples,groups,'response')
    np.testing.assert_allclose(strong[:,groups==2].sum(1),1.)
    assert np.max(abs(p.posterior(examples*.03,groups,'response')-
                      p.posterior(examples*.03,groups,'uniform')))>1.e-4


def test_predictive_median_and_lower_discrete_median():
    values = np.array([[0.,1.,2.],[-.1,.2,9.]])
    weights = np.array([[.2,.3,.5],[.5,.5,0.]])
    np.testing.assert_allclose(p.location(values,weights,'discrete'),[1.,-.1])
    np.testing.assert_allclose(p.location(values,weights,'mean'),[1.3,.05])
    m = p.location(values,weights,'response')
    np.testing.assert_allclose(np.sum(weights*ndtr((m[:,None]-values)/.15),axis=1),.5,atol=1e-8)


def test_minimal_transfer_including_missing_genes():
    n = 7
    g = np.array(list('ABCDEFG'))
    y = np.random.default_rng(633).normal(size=(n,3))*.22
    y[0] = np.nan
    training = {key:(g,np.array([20,50,100]),y) for key in ('GSE33538','GSE53405','E-MTAB-9881')}
    gains = {key:np.ones(n) for key in training}
    curves = p.forecast(training,gains,y[:,1],np.array([10,25,60]),HISTORY,
                        np.full(n,16.),np.full(n,240.),None)
    assert len(curves)==15 and 'pulse_response' in curves
    for x in curves.values():
        assert x.shape==(n,3) and np.isfinite(x).all()
    np.testing.assert_array_equal(curves['pulse_response'],curves['pulse_common'])


def test_quadrature_is_pinned_before_guard(monkeypatch):
    # The issuer blocks arbitrary NPZ access, including lazy SciPy direction tables.
    import hashlib
    def forbidden(*args,**kwargs):
        raise AssertionError('Cannot initialize a new grid after applying guard')
    monkeypatch.setattr(p.qmc,'Sobol',forbidden)
    assert hashlib.sha256(p.points().tobytes()).hexdigest()=='4365212ffdd4a55d52797ce8909c63c48b751bc0a4c458e29ba86d62f47f2855'
    assert not p.points().flags.writeable
