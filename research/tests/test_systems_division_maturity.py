import numpy as np
from scripts import systems_division_maturity as m


def test_birth_and_risk_terms_do_not_depend_on_time_or_field_identity():
    x = np.zeros((3,8))
    x[:,1] = [8,20,20]
    x[:,2] = [0,1,1]
    x[:,6] = [0,0,1]
    prob = np.array([.1,.3,.3])
    z = np.eye(3)
    v = m.design(z,x,prob).reshape(3,-1,3)
    np.testing.assert_equal(v[:,0],z)
    np.testing.assert_equal(v[:,1],.5*np.array([-1,1,1])[:,None]*z)
    np.testing.assert_allclose(v[:,4],.5*np.array([0,.5,.5])[:,None]*z)
    x[:,0] += 12
    np.testing.assert_equal(v.reshape(3,-1),m.design(z,x,prob))


def test_joint_calibration_matches_dense_augmented_regression():
    rng = np.random.default_rng(42)
    X,Y,W = [],[],[]
    terms = []
    for i,n in enumerate([8,10,9]):
        x = rng.normal(size=(n,4))
        y = rng.normal(size=n)
        w = rng.uniform(.3,1.,n)
        Z = np.zeros((n,16))
        Z[:,:4] = x
        Z[:,4*(1+i):4*(2+i)] = x
        X.append(Z)
        Y.append(y)
        W.append(w)
        terms.append(m.moments(x,y,w))
    a = np.vstack(X)*np.sqrt(np.concatenate(W))[:,None]
    b = np.concatenate(Y)*np.sqrt(np.concatenate(W))
    coef = np.linalg.solve(a.T@a+np.eye(16),a.T@b).reshape(4,4)
    np.testing.assert_allclose(m.learn(terms,'joint'),coef[1:]+coef[0],atol=1.e-12)
    for i,(gram,score) in enumerate(terms):
        expected = np.linalg.solve(gram+np.eye(4),score)
        np.testing.assert_allclose(m.learn(terms,'local')[i],expected,atol=1.e-12)


def test_weight_normalization_and_clipping():
    f = np.array([0,0,0,1])
    h = np.array([24,24,36,36])
    w = m.weights(f,h,'joint')
    np.testing.assert_allclose(w,[4/3,4/3,1/3,1.])
    np.testing.assert_equal(m.weights(f,h,'early')[2:],0.)
    a = np.array([0.,.1,.9,1.])
    np.testing.assert_allclose(m.adjust(a,np.ones(4)),[0.,.125,.925,1.])
    np.testing.assert_allclose(m.adjust(a,-np.ones(4)),[0.,.075,.875,1.])
