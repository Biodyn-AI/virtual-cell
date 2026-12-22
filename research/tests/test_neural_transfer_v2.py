from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from neural_transfer_v2 import lad_gain, paired_forecasts, shape_features, signed_edges


def test_robust_gain_and_missing_donor():
    assert lad_gain(np.ones(5), np.array([2.,2.,2.,3.,300.])) == 2
    assert lad_gain(np.ones(3), -np.ones(3)) == 0
    x=np.array([[-1.,2.,1.],[1.,-2.,1.],[0.,0.,1.]])
    y=np.array([[-.2,.4,0],[.2,-.4,0],[0,0,0]])
    f=shape_features(x,y,np.full((1,3),np.nan),np.array([[1.,0,0]]))
    np.testing.assert_array_equal(f[0],0)
    np.testing.assert_array_equal(f[2],0)
    assert f[1,0,0]>0


def test_reliability_and_ambiguous_regulation():
    a=np.array([[1.,-1.,2.,-2.],[3.,-3.,1.,-1.]])
    with_consensus=paired_forecasts(np.stack([a,a]),np.array([1,1,2,2]))
    np.testing.assert_allclose(with_consensus['pilot_target_bin'],a)
    opposite=paired_forecasts(np.stack([a,-a]),np.array([1,1,2,2]))
    np.testing.assert_allclose(opposite['pilot_target_bin'],0)
    edges=[('F','A',1),('F','B',-1),('F','A',-1)]
    np.testing.assert_array_equal(signed_edges(edges,['F'],['A','B']),[[0,1]])
