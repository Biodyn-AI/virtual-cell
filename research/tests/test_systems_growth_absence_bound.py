import numpy as np
from scripts import systems_growth_absence_bound as bound


def test_repeated_wells_and_bound():
    a = np.array([4.,-3.,6.])
    movement = np.array([[2.,2.,3.],[0.,0.,4.],[-1.,-2.,-3.]])
    pair = np.array(['x','x','z'])
    result = bound.budgets(pair,a,a[:,None]+movement)
    np.testing.assert_array_equal(result,[1.,1.5,3.25])
    # The upper bound is attainable for a hypothetical answer far along each direction.
    for j in range(3):
        for factor in [-3.,.4,1.,2.]:
            y = a+factor*movement[:,j]
            delta = abs(a-y)-abs(a+movement[:,j]-y)
            gain = .25*(delta[0]+delta[1])+.5*delta[2]
            assert gain<=result[j]+1.e-12
            if factor>=1.:
                assert abs(gain-result[j])<1.e-12
