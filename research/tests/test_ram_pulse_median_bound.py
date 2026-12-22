from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bound_ram_pulse_median import median_bound


def test_worst_case_median_change_respects_empirical_order_and_unknown_cells():
    x=np.array([1.,2.,3.,9.,10.]);pulse=np.array([False,False,True,False,True])
    m=median_bound(x,pulse)
    assert m=={'n':5,'removed':2,'all':3.,'after_observed':2.,'after_highest':2.,'after_lowest':9.}
    assert median_bound(x,np.zeros(5,dtype=bool))['after_highest']==3.
    with pytest.raises(ValueError):
        median_bound(x,np.ones(5,dtype=bool))
