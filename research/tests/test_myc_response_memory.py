from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_myc_response_memory import propagate


def test_memory_neutral_at_equilibrium_and_recovers_after_sustained_step():
    k=np.log(2)/48
    driver=np.ones(1440)*.3;birth=np.ones(1440)*k
    sustained=propagate(driver,birth,1.,1.,1.,k,2.,0.)[0]
    adaptive=propagate(driver,birth,1.,1.,1.,k,2.,1.)[0]
    assert sustained[-1]==pytest.approx(.09,abs=1e-6)
    assert adaptive[180]<adaptive[-1]<.31
    flat=propagate(np.ones(30),np.ones(30)*k,1.,1.,1.,k,4.,3.)[0]
    assert max(abs(flat-1))<1e-10
