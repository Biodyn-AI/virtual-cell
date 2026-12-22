import numpy as np


def test_posterior_uses_the_culture_once_and_honors_the_depth_limit():
    from repeat_hek_sister_fraction import count_posterior

    counts = np.array([[0, 0], [10, 4], [1000, 400]])
    prior = np.full(3, .1)
    answer = count_posterior(prior, counts, 10., 10.)
    np.testing.assert_allclose(answer, [.1, .25, .25])


def test_selecting_posterior_can_choose_an_informative_prior():
    from repeat_hek_sister_fraction import choose_posterior, count_posterior

    ref = np.array([[50, 25], [100, 40], [200, 80], [250, 150]])
    prior = np.array([.15, .12, .13, .14])
    truth = count_posterior(prior, ref, 64., 16.)
    concentration, cap = choose_posterior(prior, ref, truth)
    np.testing.assert_allclose(count_posterior(prior, ref, concentration, cap), truth)


def test_reference_view_does_not_depend_on_the_two_target_cultures():
    from repeat_hek_sister_fraction import reference_features

    early = np.array([[.2, .5], [.1, .3]])
    prior = np.array([.12,.08])
    counts = np.array([[[100,12],[200,24],[300,32]],[[40,6],[50,15],[60,8]]])
    x = reference_features(early, prior, np.full(2,.1), counts[:,0])
    counts[:,1:,:] = 10000
    np.testing.assert_array_equal(x,reference_features(early,prior,np.full(2,.1),counts[:,0]))
