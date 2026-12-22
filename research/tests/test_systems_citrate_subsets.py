import numpy as np
from scripts import systems_citrate_subsets as forms
from scripts import systems_citrate_subsets_score as score


def test_combinations_align_and_normalize():
    assert forms.masks(['a','b'])==[(),('a',),('b',),('a','b')]
    weights = forms.probabilities(2,.25)
    np.testing.assert_allclose(weights,[.5625,.1875,.1875,.0625])
    np.testing.assert_equal(forms.probabilities(4,.5),np.full(16,1/16))


def test_kernel_matches_literal_weighted_primal():
    rng = np.random.default_rng(888)
    x = rng.normal(size=(11,9))
    x[:,1] = 4.
    train = np.arange(11)<8
    w = rng.dirichlet(np.ones(8))
    r = rng.normal(size=(8,6))
    fit,gap = forms.ridge(x,train,w,r)
    assert gap<1.e-10
    from scripts.systems_citrate_auxiliary import conventional
    np.testing.assert_allclose(fit,conventional(x,train,r,w)[0],atol=1.e-12)


def test_donor_contributions_include_interactions():
    risk = np.array([[10.,6.,8.,1.],[8.,8.,7.,6.]])
    np.testing.assert_allclose(score.contributions(risk,2),[[5.5,3.5],[.5,1.5]])
    baseline = np.ones((3,8))
    np.testing.assert_array_equal(score.contributions(baseline,3),np.zeros((3,3)))
