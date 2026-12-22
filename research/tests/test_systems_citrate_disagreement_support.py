"""1004. Held corrections, ordering and complete paired summaries."""
import numpy as np
from scripts import systems_citrate_disagreement_support as m


def test_identify_wrong_direction_and_crossings_exactly():
    a = np.array([[.2,-.1,-.1,.1,0.,-.1]])
    b = np.array([[.3,.15,-.1,-.05,-.2,-.1]])
    out = m.movement(a,b)
    np.testing.assert_allclose(out['wrong'],[(.1+.2)/2])
    np.testing.assert_allclose(out['crossed'],[.05/2])
    np.testing.assert_allclose(out['help'],[.05/2])
    np.testing.assert_allclose(out['distance'],[abs(a-b).sum()/2])
    np.testing.assert_allclose(out['gain'],[-.15])
    np.testing.assert_allclose(out['M2'],[-.025])


def test_pooled_gain_and_rotation_order():
    d = np.array([3,5,3])
    a = np.array([[.1,-.1],[-.2,.2],[-.2,.2]])
    b = np.array([[-.1,.1],[.3,-.3],[.1,-.1]])
    part = m.split(d,a,b)
    np.testing.assert_allclose(part['aggregate'],[.05,-.1])
    np.testing.assert_allclose(part['excess'],0.,atol=1.e-14)
    np.testing.assert_allclose(part['net'],[.05,-.1])
    d = np.array([3,3,5,5,7])
    order = m.rotation(d)
    np.testing.assert_allclose(order['actual'],[1/3,1/3,.5])
    np.testing.assert_allclose(order['expected'],[1/3,1/3,1/3])


def test_covariance_includes_within_person_variation():
    d = np.array([1,1,1,3])
    h = np.array([0.,.5,1.,.5])
    change = np.array([-1.,0.,1.,.5])
    W = np.array([[.5,.5],[1.,0.],[0.,1.]])
    np.testing.assert_allclose(m.covariance(d,h,change,W),[1./6,1./3,0.])
