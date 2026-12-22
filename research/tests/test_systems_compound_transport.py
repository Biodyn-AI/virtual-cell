import numpy as np
from scripts import systems_compound_transport as m


def test_transport_distances_respect_count_order_and_small_totals():
    z = np.eye(4)
    whole,scaled = m.distance(z)
    np.testing.assert_allclose(whole,np.abs(np.subtract.outer(np.arange(4),np.arange(4)))/3)
    np.testing.assert_allclose(scaled[1:,1:],np.abs(np.subtract.outer(np.arange(3),np.arange(3)))/2/1.02)
    assert np.isfinite(scaled).all()


def test_exclude_every_tumor_of_one_person_and_do_not_use_missing_mass():
    generator = np.random.default_rng(42)
    d = np.array([3,5,5,6,6])
    values = [generator.dirichlet(np.ones(c),size=8) for c in (3,4,5)]
    first,_ = m.predict(d,values,1)
    values[1][d.tolist().index(5):3] = 0.
    second,_ = m.predict(d,values,1)
    np.testing.assert_allclose(first[d==5],second[d==5],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(second.sum(2),1.)
    assert (second>=0).all()


def test_matched_reference_affects_only_models_allowed_to_see_it():
    d = np.array([0,1,2])
    z = np.tile([0.,.5,.5],(6,1))
    v = [z.copy(),z.copy()]
    a,_ = m.predict(d,v,0)
    v[0][3] = [0.,1.,0.]
    b,_ = m.predict(d,v,0)
    assert abs(a[0,-1,0]-b[0,-1,0])>.01
    np.testing.assert_allclose(a[:,m.MODES.index('tumors')],b[:,m.MODES.index('tumors')])
