import numpy as np
from scipy.stats import spearmanr
from repeat_turnover_16h_ordering import consensus, rank_uncertainty


def test_consensus_is_unchanged_under_separate_monotone_source_transforms():
    x=np.array([[.2,np.nan,.3],[.4,.15,.4],[.7,.35,np.nan],[.8,.65,.6],[.9,.85,.7]])
    a=consensus(x,4,1)
    y=x.copy();y[:,0]=y[:,0]**3;y[:,1]=10*y[:,1]+8;y[:,2]=np.sqrt(y[:,2])
    np.testing.assert_allclose(consensus(y,4,1),a)
    assert a[0]<a[1]<a[-1]
    assert consensus(np.r_[x,[[np.nan]*3]],4,1)[-1]==0


def test_resampled_rank_associations_handle_duplicate_indices_and_tied_predictions():
    p=np.array([[1.,2.,3.],[1,1,1],[3,2,2],[4,2,4],[5,4,4],[7,2,3]])
    y=np.array([.4,.5,.5,.8,.2,.4])
    test=rank_uncertainty(y,p,96,23)
    rng=np.random.default_rng(23);rep=[]
    for f in rng.multinomial(len(y),np.full(len(y),1/len(y)),size=96):
        ii=np.repeat(np.arange(len(y)),f);scores=[]
        for j in range(p.shape[1]):
            a,b=y[ii],p[ii,j]
            v=spearmanr(a,b).statistic if np.ptp(a) and np.ptp(b) else 0.
            scores.append(v)
        rep.append(scores[0]-max(scores[1:]))
    np.testing.assert_allclose(test['strongest_interval95'],np.quantile(rep,[.025,.975]),atol=1e-14)


def test_external_rank_field_preserves_ties_and_reselects_the_comparator():
    from repeat_turnover_16h_ordering_score import rank_review
    p=np.array([[.4,.4,.7],[.3,.3,.85],[.2,.1,.2],[.6,.7,.5],[.9,.8,.1],[.3,.2,.3]])
    y=np.column_stack([p[:,0],p[:,0]+.05]);y[0,1]=np.nan
    tested=rank_review(y,p,['model','plain','rival'],32)
    assert tested['strongest']=='plain' and tested['gain']>0
    assert tested['uncertainty']['gene_and_culture']['draws']==32
