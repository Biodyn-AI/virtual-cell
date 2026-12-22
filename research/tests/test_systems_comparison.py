import numpy as np
import pytest
from vhcell.systems_comparison import compare, group_losses, averages, diagnostics


def test_chromosome_bootstrap_reselects_winner_and_keeps_study_weights():
    # 3 clusters with different informative cells per study and opposing winners.
    labels = ['full','one','two']
    sizes = np.array([[3,2,7],[1,5,9]])
    losses = np.array([[[1,0,9],[3,4,0],[2,4,7]],[[2,1,1],[3,0,7],[8,6,0]]],dtype=float)
    calculated = compare(losses,sizes,labels,'full',{'field':['one','two']},draws=256,seed=143)
    weights = np.random.default_rng(143).integers(3,size=(256,3))

    def literal(idx):
        tot = np.mean([losses[k,idx].sum(0)/sizes[k,idx].sum() for k in range(2)],axis=0)
        return min(tot[1:])-tot[0]
    changes = [literal(i) for i in weights]
    row = calculated[0]
    assert row['gain'] == pytest.approx(literal([0,1,2]))
    np.testing.assert_allclose(row['omissions'], [literal([j for j in range(3) if j!=h]) for h in range(3)])
    np.testing.assert_allclose([row['lower_97_5'],row['upper_97_5']], np.quantile(changes,[.0125,.9875]))
    np.testing.assert_allclose(averages(losses,sizes,np.eye(3)),(losses/sizes[:,:,None]).mean(0))


def test_undefined_relative_improvement_retains_absolute_gain():
    totals = np.array([[[1,0],[2,0],[1,1]]],dtype=float)
    counts = np.full((1,3),2)
    item, = compare(totals,counts,['model','zero'],'model',{'zero':['zero']},draws=256)
    assert item['undefined'] > 0
    assert item['lower_pct_95'] is None
    assert np.isfinite(item['lower_95'])


def test_group_sums_exclude_only_nonfinite_labels():
    truth = np.array([[0,1],[np.nan,2],[4,5],[6,7]])
    pred = np.stack([np.zeros_like(truth),np.ones_like(truth)])
    losses, counts = group_losses(truth,pred,np.array(['1','2','1','3']),['1','2','3'])
    np.testing.assert_array_equal(counts,[4,1,2])
    np.testing.assert_array_equal(losses,[[10,8],[2,1],[13,11]])
    stats = diagnostics(truth,pred[0])
    assert stats['observations']==7 and stats['mae']==pytest.approx(25/7)
    assert stats['correlation'] is None and stats['bias']==pytest.approx(-25/7)
    pred[1,2,0]=np.nan
    with pytest.raises(ValueError):
        group_losses(truth,pred,np.array(['1','2','1','3']),['1','2','3'])
