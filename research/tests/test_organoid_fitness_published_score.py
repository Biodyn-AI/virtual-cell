from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_fitness_published_score import evaluate


def test_stable_gene_order_alone_has_no_patient_specificity():
    y=np.array([[1.,3.],[2.,5.],[4.,6.]])
    forecasts={'individual':y.copy(),'static':np.tile(y.mean(0),(3,1))}
    report=evaluate(y,forecasts,np.array(['a','b','c']),resamples=20)
    assert abs(report['methods']['individual']['specificity']-1)<1e-8
    assert report['methods']['static']['specificity']==0
    assert report['methods']['static']['target_spearman_median']==0
    assert report['methods']['individual']['mae']==0
