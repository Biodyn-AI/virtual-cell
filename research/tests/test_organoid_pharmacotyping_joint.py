from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_pharmacotyping_joint import mixture_weights


def test_common_weight_uses_each_drug_equally_with_missing_outcomes():
    pilot=np.zeros((4,2))
    rna=np.ones((4,2))
    measured=np.array([[.2,.8],[.2,np.nan],[.2,np.nan],[.2,np.nan]])
    shared,per=mixture_weights(pilot,rna,measured)
    np.testing.assert_allclose(per,[.2,.8]); np.testing.assert_allclose(shared,.5)


def test_weight_cannot_extrapolate_or_learn_from_identical_forecasts():
    pilot=np.zeros((5,2));rna=np.ones((5,2));rna[:,0]=0
    shared,per=mixture_weights(pilot,rna,np.full((5,2),1.2))
    assert shared==1.
    np.testing.assert_allclose(per,[0,1])
