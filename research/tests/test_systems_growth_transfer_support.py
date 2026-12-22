import numpy as np
import pandas as pd
from scripts import systems_growth_transfer_support as m


def test_match_both_roles_without_lot_or_line_drift():
    rows = pd.DataFrame(dict(first=list('ABABBBA'),second=list('BABAAAB'),
             date=[1,3,1,1,3,2,1],line=list('XYYXYXX'),dose_a=[50,40,60,40,30,40,51],
             dose_b=[40,50,45,50,50,50,41]))
    np.testing.assert_array_equal(m.matched(rows[:3],rows[3:]),[2,1,0,0])


def test_identity_under_crossed_weights():
    w=np.array([[.2,.3,.5],[1.,0.,0.]])
    d=np.array([[2.,-3.],[4.,5.],[-1.,2.]])
    contribution=m.decompose(w,d,np.array([2,0,2]))
    np.testing.assert_allclose(contribution.sum(1),w@d)
    np.testing.assert_allclose(contribution[:,1],0.)
    np.testing.assert_allclose(contribution[1,2],d[0])
