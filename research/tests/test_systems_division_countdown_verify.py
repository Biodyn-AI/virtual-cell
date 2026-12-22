import numpy as np
from scripts import systems_division_countdown as m
from scripts import systems_division_countdown_verify as v


def test_stages_match_nominee_and_refits():
    for mode in m.FITS:
        np.testing.assert_equal(v.schedule(mode),m.paths(mode))


def test_recover_em_and_outcomes_for_all_fits():
    rng = np.random.default_rng(59)
    for mode in m.FITS:
        observations = rng.normal(size=(90,4,3 if mode=='changes' else 5))
        y = rng.integers(6,size=90)
        params = v.reestimate(observations,y,mode)
        expected = m.fit(observations,y,mode)
        for a,b in zip(params,expected,strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-11)
        actual = v.probabilities(observations,params,mode)
        np.testing.assert_allclose(actual,m.posterior(observations,expected,mode),atol=1.e-11)


def test_separate_projections_include_only_available_early_outcomes():
    rng = np.random.default_rng(433)
    x,p = rng.normal(size=(73,30)),rng.uniform(0,1,size=73)
    prob = rng.dirichlet(np.ones(6),size=73)
    for direct in (True,False):
        expected = m.features(x,p,prob,54,direct)
        np.testing.assert_allclose(v.adjust(x,p,prob,54,direct),expected,atol=1.e-12)
