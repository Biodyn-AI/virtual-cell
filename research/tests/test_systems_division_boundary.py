import numpy as np
from scripts import systems_division_boundary as m


def test_exchange_conservation_and_singleton():
    area = np.array([3., 12., 1.])
    centers = np.array([[0., 1.], [1., 1.], [1., 3.]])
    change = np.array([1., -2., 4.])
    r = np.sqrt(area/np.pi)
    # Naive independent construction over unordered pairs.
    laplace = np.zeros((3,3))
    for i in range(3):
        for j in range(i):
            d = np.linalg.norm(centers[j]-centers[i])
            w = np.sqrt(area[i]*area[j])*np.exp(-.5*(d/(r[i]+r[j]))**2)
            v = np.eye(3)[i]-np.eye(3)[j]
            laplace += w*np.outer(v,v)
    signal = m.exchange(area,change,centers)
    np.testing.assert_allclose(signal[:,0],change/area-np.linalg.solve(np.diag(area)+laplace,change))
    np.testing.assert_allclose(area@signal[:,[0,2,3,4]],0.,atol=1.e-12)
    np.testing.assert_allclose(m.exchange(area[:1],change[:1],centers[:1]),0.,atol=1.e-12)
    np.testing.assert_allclose(m.exchange(area,.2*area,centers)[:,0],0.,atol=1.e-12)


def test_orientation_units_and_assignment():
    rng = np.random.default_rng(42)
    a,c,z = rng.uniform(.5,2.,9),rng.normal(size=9),rng.normal(size=(9,2))
    order = rng.permutation(9)
    new = m.exchange(9*a[order],9*c[order],(3*z[order,::-1])+7)
    np.testing.assert_allclose(new,m.exchange(a,c,z)[order],atol=1.e-13)


def test_projection_has_no_query_dependency():
    rng = np.random.default_rng(4)
    x,y = rng.normal(size=(40,6)),rng.normal(size=(40,20))
    expected = np.linalg.lstsq(np.vstack([x[:12],np.eye(6)]),
                                np.vstack([y[:12],np.zeros((6,20))]),rcond=None)[0]
    np.testing.assert_allclose(m.residual(x,y,12),y-x@expected,atol=1.e-12)
    y[24:] = 1.e5
    np.testing.assert_allclose(m.residual(x,y,12)[:22],(y-x@expected)[:22],atol=1.e-12)


def test_hierarchical_ridge_matches_augmented_least_squares():
    rng = np.random.default_rng(97)
    X = [rng.normal(size=(n,4)) for n in (15,70,6)]
    y = [rng.normal(size=len(x)) for x in X]
    extra = np.zeros((91,12))
    left = 0
    for i,v in enumerate(X):
        extra[left:left+len(v),4*i:4*i+4] = v
        left += len(v)
    matrix = np.column_stack((np.vstack(X),extra))
    penalty = np.repeat([50.,200.,200.,200.],4)
    truth = np.linalg.lstsq(np.vstack([matrix,np.diag(np.sqrt(penalty))]),
                             np.r_[np.concatenate(y),np.zeros(16)],rcond=None)[0]
    np.testing.assert_allclose(m.pool(X,y).ravel(),truth,atol=1.e-12)
