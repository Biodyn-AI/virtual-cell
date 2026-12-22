"""1012 supplement. Exact starts, opposite moves and both sizes of overshoot."""
import numpy as np
from scripts import systems_growth_gradients_movement as moves


def test_effects():
    a = np.zeros(7)
    y = np.array([4.,4.,4.,4.,4.,4.,0.])
    b = np.array([0.,-1.,2.,4.,5.,9.,1.])
    matrix = moves.effects(a,b,y)
    assert matrix.shape==(7,len(moves.COLUMNS))
    actual = dict(zip(moves.COLUMNS,matrix.T))
    np.testing.assert_array_equal(actual['toward'],[0.,0.,2.,4.,5.,9.,0.])
    np.testing.assert_array_equal(actual['away'],[0.,1.,0.,0.,0.,0.,1.])
    np.testing.assert_array_equal(actual['overshoot_cost'],[0.,0.,0.,0.,2.,10.,0.])
    np.testing.assert_array_equal(actual['oracle'],[0.,0.,2.,4.,4.,4.,0.])
    np.testing.assert_array_equal(actual['improves'],[0.,0.,1.,1.,1.,0.,0.])
    np.testing.assert_array_equal(matrix,moves.effects(a,-b,-y))
