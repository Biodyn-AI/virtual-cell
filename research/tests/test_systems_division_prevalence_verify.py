import numpy as np
from scripts import systems_division_prevalence as model
from scripts import systems_division_prevalence_verify as check


def test_replay_preserves_posterior_for_large_images_and_stressful_rates():
    rng = np.random.default_rng(59)
    for n in (1,2,7,84,175):
        for pi,k in ((.01,16),(.023,256),(.3,64)):
            s = rng.beta(.4,2,n)
            s[:2] = [.00001,.99999][:min(n,2)]
            predicted = check.count_marginal(s,pi,k)
            np.testing.assert_allclose(predicted,model.posterior(s,pi,k),atol=5.e-11,rtol=0.)


def test_tied_cutoff_and_unmoved_list():
    scores = np.array([.03,.04,.04,.01])
    np.testing.assert_equal(check.slots(scores),[0,.5,.5,0])
    np.testing.assert_equal(check.slots(scores),check.slots(model.posterior(scores,.08,16)))
