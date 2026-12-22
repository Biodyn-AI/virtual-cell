import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_kappler_myc_balance import required_births


def test_interval_births_recover_distinct_constant_and_variable_inputs():
    # A constant loss k and birth proportional to k*P0*exp(k*t) have
    # the normalized exact stock (exp(k*t)+exp(-k*t))/2 from unit stock.
    minutes=np.array([0,15,45,60],dtype=float)
    k=np.log(2)/20
    stock=np.cosh(k*minutes)
    expected=(np.exp(k*minutes[1:])+np.exp(k*minutes[:-1]))/2
    np.testing.assert_allclose(required_births(minutes,stock,20),expected,rtol=1e-13)
    np.testing.assert_allclose(required_births(minutes,np.ones(4),20),1)
    np.testing.assert_allclose(required_births(minutes,np.exp(-k*minutes),20),0,atol=1e-15)


def test_interval_births_preserve_physical_incompatibility_and_require_baseline():
    # An observed loss exceeding the fixed no-birth decline has a negative
    # conditional input, which should remain visible to the investigator.
    assert required_births([0,20],[1,.25],20)[0]==pytest.approx(-.5)
    for clock,stock,half in [([0,0],[1,.9],20),([0,1],[.9,.9],20),([0,1],[1,.9],0)]:
        with pytest.raises(ValueError):
            required_births(clock,stock,half)
