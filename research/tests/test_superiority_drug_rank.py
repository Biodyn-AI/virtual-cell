from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_drug_rank import jackknife_ranks

def test_exact_deletion_matches_scipy_with_ties_and_missingness():
    rng=np.random.default_rng(42); y=rng.normal(size=(13,4));x=np.round(y+rng.normal(size=y.shape),0)
    y[[0,3],0]=np.nan;x[:,2]=0;y[1,3]=np.nan
    center,removed=jackknife_ranks(x,y)
    def direct(take):
        scores=[]
        for j in range(4):
            keep=take&np.isfinite(y[:,j])
            if keep.sum()>=8 and np.ptp(y[keep,j])>1e-10:
                scores.append(spearmanr(x[keep,j],y[keep,j]).statistic if np.ptp(x[keep,j])>1e-10 else 0)
        return np.mean(scores)
    np.testing.assert_allclose(center,direct(np.ones(13,bool)),atol=1e-12)
    np.testing.assert_allclose(removed,[direct(np.arange(13)!=i) for i in range(13)],atol=1e-12)
