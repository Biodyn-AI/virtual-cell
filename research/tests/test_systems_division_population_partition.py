import numpy as np
from scripts import systems_division_population_partition as m


def test_frame_offset_and_swapped_risks():
    y = np.array([0.,1.,0.,1.])
    f = np.array([6,6,6,6])
    h = np.array([12,12,16,16])
    p = np.array([[.2,.7],[.8,.3],[.3,.3],[.7,.7]])
    # Same image means, with first image ordering reversed in column 2.
    a = m.partition(p,y,f,h)
    np.testing.assert_allclose(a[0,:,1],0.,atol=1.e-15)
    np.testing.assert_allclose(a[0,:,2],[.065,.29])
    q = p+np.array([[.1],[.1],[0.],[0.]])
    b = m.partition(q,y,f,h)
    np.testing.assert_allclose((b-a)[0,:,0],.005)
    np.testing.assert_allclose((b-a)[0,:,1],.005)
