import numpy as np
from scripts import protein1073_score as score


def test_reselection_uses_one_shared_method_for_the_entire_draw():
    losses = np.array([[.4,.8,.2,.3],[.4,.1,.9,.8]])
    w = np.array([[.5,.5],[1.,0.],[0.,1.],[.5,.5]])
    v,j = score.scan(w,losses,{'all':[1,2,3],'subset':[1,3]},width=2)
    np.testing.assert_array_equal(j['all'],[1,2,1,1])
    np.testing.assert_allclose(v['all'],[.45,.2,.1,.45])
    np.testing.assert_allclose(v['subset'],[.45,.3,.1,.45])
    assert np.mean(losses[:,1:].min(1))<.4<v['all'][0]


def test_cohort_resampling_is_exact_and_person_mass_is_preserved():
    n = [3,4,6,3,7,5]
    w,cohort = score.weights(n,100)
    assert w.shape==(1+sum(n)+6+3+100,sum(n)) and cohort.shape==(46656,6)
    np.testing.assert_allclose(w.sum(1),1.)
    np.testing.assert_allclose(cohort.mean(0),np.ones(6)/6)
    np.testing.assert_allclose(w[1:1+sum(n)].diagonal(),0.)
    for sl in np.split(w[-100:],np.cumsum(n)[:-1],axis=1):
        np.testing.assert_allclose(sl.sum(1),1./6)
    np.testing.assert_array_equal(w[1+sum(n)+6,:7],0.)
