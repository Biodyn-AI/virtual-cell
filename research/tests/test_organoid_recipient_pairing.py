from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_recipient_calibration_pairing import pairing_metrics


def test_pairwise_lookup_matches_literal_tissue_preserving_shuffle():
    outcome=np.array([[0.,2.],[2.,4.],[1.,0.],[8.,3.],[9.,6.]])
    forecast=outcome+[[.2,0],[.5,.1],[.3,.4],[-1,.3],[.1,1.]]
    labels=np.array(['a','a','a','b','b'])
    perm=np.array([[0,1,2,3,4],[1,2,0,4,3]])
    mae,corr=pairing_metrics(outcome,forecast,labels,perm)
    for i,order in enumerate(perm):
        np.testing.assert_allclose(mae[i],abs(outcome-forecast[order]).mean())
        a=outcome.copy();b=forecast[order].copy()
        for label in np.unique(labels):
            subset=labels==label
            a[subset]-=a[subset].mean(0);b[subset]-=b[subset].mean(0)
        np.testing.assert_allclose(corr[i],(a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
    with pytest.raises(ValueError):
        pairing_metrics(outcome,forecast,labels,np.array([[0,1,3,2,4]]))
