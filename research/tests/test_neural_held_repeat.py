from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_held_repeat import assess


def test_identical_replicates_retrieve_distinct_interventions():
    profile=np.array([[1.,-1.,0.],[-1.,0.,1.],[0.,1.,-1.]])
    measured=np.stack((profile,profile))
    vals=assess(measured,measured[::-1])
    assert np.all(vals['mae']==0) and np.all(vals['first_place']==1)
    np.testing.assert_allclose(vals['identity'],1.5)
