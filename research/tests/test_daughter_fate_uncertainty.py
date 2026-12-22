from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from daughter_fate_uncertainty import cluster_totals, weighted_gains


def test_weight_by_clock_and_resample_repeated_daughter_as_one():
    rows=[dict(id=4,hour=1),dict(id=4,hour=7),dict(id=9,hour=7),dict(id=9,hour=13)]
    losses=np.array([[.1,.2],[.3,.4],[.7,.8],[.9,.6]])
    totals, counts=cluster_totals(rows, losses)
    assert np.array_equal(counts, [[1,1,0],[0,1,1]])
    np.testing.assert_allclose(weighted_gains(np.array([[1,1],[2,1]]),totals,counts),
                               [[(.1+.5+.9)/3,(.2+.6+.6)/3],
                                [(.1+1.3/3+.9)/3,(.2+1.6/3+.6)/3]])


def test_gain_is_a_joint_paired_difference():
    rows=[dict(id=c,hour=h) for c in (2,3) for h in (1,7,13)]
    d=np.ones((6,2)) * [.1,-.2]
    totals, counts=cluster_totals(rows,d)
    np.testing.assert_allclose(weighted_gains(np.array([[2,0],[0,2],[1,1]]),totals,counts),
                               [[.1,-.2]]*3)
