import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_trplet_controls import certified_columns


def test_control_filter_uses_both_reference_queries_for_each_gene():
    controls=np.array([[.2,.3,.4],[.3,.4,.5]])
    pred=controls+np.array([[1e-8,0,1e-3],[1e-8,.0006,0]])
    eligible,errors=certified_columns(controls,pred)
    np.testing.assert_array_equal(eligible,[True,False,False]);assert errors[1]>.0005
    with pytest.raises(ValueError):certified_columns(controls,pred[0])
