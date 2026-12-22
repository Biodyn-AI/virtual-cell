import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_nomination_skips_missing_observations_and_breaks_ties_on_frozen_axis():
    from pancrispr_selective import hit_rates
    y=np.array([[np.nan,-.4,-1.,-.6]])
    p=np.array([[-10.,-.5,-.5,-.5]])
    np.testing.assert_array_equal(hit_rates(p,y,np.ones(4,bool),2),[.5])
