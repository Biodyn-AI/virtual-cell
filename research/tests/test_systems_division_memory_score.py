"""978. Check calibration inputs and scoring against explicit small cases."""
import numpy as np
from scripts import systems_division_memory_score as m


def test_timing_information():
    probs = np.array([[.4,.2,.1,.05,.1,.15],[.58,.22,.07,.07,.04,.02]])
    expected = [[np.log(.2/.8),np.log(.4/.4),.25,.375],
                [np.log(.22/.78),np.log(.2/.58),.35,.70]]
    np.testing.assert_allclose(m.features(probs),expected,rtol=0.,atol=1.e-12)


def test_raw_scores():
    f = np.array([3,5,3,3])
    y = np.array([0,1,1,0])
    p = np.array([[.2,.3,.1],[.5,.4,.7],[.1,.2,.1],[.5,.4,.4]])
    score = m.raw_score(f,y,p)
    for k,j in [('recent',1),('pooled',2)]:
        expected = (p[:,j]-y)**2-(p[:,0]-y)**2
        means = [np.mean(expected[f==r]) for r in [3,5]]
        np.testing.assert_allclose(score[k]['gain'],np.mean(means))
        np.testing.assert_allclose(score[k]['omissions'],means[::-1])


def test_shift_only_changes_one_image():
    rng = np.random.default_rng(44)
    n = 48
    f = np.tile([7,3,9],20)
    h = np.repeat([24,46,48,50],[24,24,6,6])
    raw = rng.uniform(.02,.4,(n+12,2))
    lag = rng.integers(-1,5,n)
    anchor = rng.uniform(.01,.45,12)
    z = rng.dirichlet([30,5,1,1,1,1],(3,2,n+12))
    matrix,models = m.forecast(z,raw,lag,f,h,anchor)
    assert matrix.shape==(12,13)
    np.testing.assert_allclose(matrix[:,7:10],z.mean(1)[:,n:,2:].sum(-1).T)
    z[0,0,n] = z[0,0,n,::-1]
    alternate,notes = m.forecast(z,raw,lag,f,h,anchor)
    assert notes==models
    np.testing.assert_equal(matrix[6:],alternate[6:])
    np.testing.assert_equal(matrix[1:3],alternate[1:3])
