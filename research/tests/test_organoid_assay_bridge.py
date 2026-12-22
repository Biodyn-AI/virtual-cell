from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_assay_bridge import fit_bridge, project


def test_bridge_recovers_offset_and_slope_on_distinct_baselines():
    source=np.array([[0,6],[1,8],[2,10],[3,12]],dtype=float)
    target=source*.5+np.array([-2,4])
    bridge=fit_bridge(source,target)
    np.testing.assert_allclose(project(source,bridge),target)


def test_flat_gene_transfers_center_with_finite_slope():
    source=np.array([[2,1],[2,2],[2,3]],dtype=float)
    target=np.array([[7,2],[7,4],[7,6]],dtype=float)
    bridge=fit_bridge(source,target)
    np.testing.assert_allclose(project(source,bridge),target)
    assert np.isfinite(bridge['slope']).all()


def test_bridge_rejects_mismatched_training_arrays():
    with pytest.raises(ValueError):
        fit_bridge(np.ones((4,2)),np.ones((2,4)))
