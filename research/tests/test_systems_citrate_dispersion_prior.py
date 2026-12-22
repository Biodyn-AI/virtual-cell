"""Known-covariance checks for the post hoc prior calculation."""
import numpy as np
import pytest
from scripts import systems_citrate_dispersion_prior as m


def test_known_case():
    C=np.full((4,4),.2)+np.eye(4)
    h=np.array([True,False,True,False])
    # Condition a constant covariance on two observations with independent noise.
    V=1.+1./7.
    s=np.linspace(.1,2.,60).reshape(2,5,6)
    d=np.linspace(.25,1.2,30).reshape(5,6)
    spreads=np.sqrt(V*d/6.)*s
    fraction,delta=m.recover(C,h,s,spreads)
    assert delta<1.e-12
    np.testing.assert_allclose(fraction,.25/d)
    spreads[0]*=2.
    with pytest.raises(ValueError):
        m.recover(C,h,s,spreads)


def test_refuse_impossible_negative_empirical_contribution():
    h=np.array([True,False])
    with pytest.raises(ValueError):
        m.recover(np.eye(2),h,np.ones((1,5,6)),np.full((1,5,6),.001))
