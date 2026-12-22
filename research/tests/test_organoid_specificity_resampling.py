from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_genome_by_patient import moments
from organoid_specificity_resampling import correlations


def test_resampled_correlation_equals_explicitly_repeated_donors():
    rng=np.random.default_rng(763)
    y=rng.normal(size=(8,15));p=rng.normal(size=y.shape)
    tissues=np.array(['a']*4+['b']*4)
    w=np.array([[0,1,1,2,2,1,1,0],[1]*8])
    actual=correlations(y,p,tissues,w)
    truth=[]
    for row in w:
        ids=np.repeat(np.arange(len(y)),row)
        truth.append(moments(y[ids],p[ids],tissues[ids]))
    np.testing.assert_allclose(actual,truth,atol=1e-12)
