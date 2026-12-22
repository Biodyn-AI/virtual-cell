import numpy as np
from scripts.scale1102_audit import supported, summary


def test_two_occurrences_of_same_dose_required():
    a = np.array([['a','p','1','u','1'],['b','p','1','u','2'],
                  ['d','p','7','u','3'],['e','p','1','u','4']])
    np.testing.assert_equal(supported(a,[0,1],[2,3]),[False,True])


def test_macro_separates_plates_and_omissions():
    x = summary({'3':np.array([[2.,1.],[2.,1.]]),'6':np.array([[6.,6.]])})
    assert x['n']==3 and x['gain_pct']==12.5
    assert x['omissions']=={'3':0.,'6':50.}
