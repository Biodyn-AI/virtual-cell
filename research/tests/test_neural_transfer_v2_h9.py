from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from neural_transfer_v2_h9 import source_terms, pilot_parts


def test_separate_source_agreement_and_ignore_unavailable_genes():
    values=np.array([[[4.,0,1],[0,0,0]], [[4.,0,1],[0,0,0]]])
    labs={'hon':(['A','B'],values)}
    raw,stable,confirmed,prior=source_terms(labs,'A',np.array([1,-1,-1]),np.zeros(3))
    np.testing.assert_allclose(raw,[4,0,1])
    np.testing.assert_allclose(stable,[2,0,.5])
    np.testing.assert_allclose(confirmed,[2,0,0])
    assert not prior.any()


def test_pilot_common_removed_before_reliability_estimation():
    a=np.arange(12,dtype=float).reshape(3,4)
    common,global_,binned=pilot_parts(np.stack([a,a]),np.arange(4))
    np.testing.assert_allclose(common+global_,a)
    np.testing.assert_allclose(common+binned,a)
