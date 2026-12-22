import numpy as np
from scripts import systems_division_inheritance_limits as limit


def test_endpoints_and_basis():
    a = np.array([.1,.8,.2,.3])
    p = np.array([[.4,.2],[.4,.65],[.2,.2],[.3,.3]])
    y = np.array([0,1,1,0])
    errors = limit.lower_errors(a,p,y,np.array([1,1,0,0],bool),np.array([1,1,1,0],bool))
    np.testing.assert_allclose(errors['menu'],[.01,.04,.64,.09])
    np.testing.assert_allclose(errors['sign'],[0,.0025,.64,.09],atol=1.e-14)
    np.testing.assert_allclose(errors['complete'],[0,0,.64,.09])
    np.testing.assert_allclose(errors['birth'],[0,0,0,.09])


def test_bound_inversion_handles_zero_and_constant_unreachable():
    assert limit.scale(lambda x:x>=0,32)==[0,0]
    assert limit.scale(lambda x:False,32) is None
    l,r = limit.scale(lambda x:x>1.3,32)
    assert l<=1.3<r and r-l<1.e-6
