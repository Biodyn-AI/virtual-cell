import numpy as np
from scripts.repeats1102 import unique_conditions


def test_repeated_condition_on_other_plate_is_excluded():
    x = np.array([['a','b','1','u','1'],['a','b','1','u','2'],
                  ['a','b','1','n','1'],['a','b','2','u','1']])
    np.testing.assert_equal(unique_conditions(x),[False,False,True,True])
