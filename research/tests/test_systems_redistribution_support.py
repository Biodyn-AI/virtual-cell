"""Synthetic fixtures only. The real packets require the final 798 digest."""
import numpy as np
import pytest

from scripts import systems_redistribution_support as support


def sample():
    control=np.array([[[0., 0., 2.], [0., 3., 1.]],
                      [[0., 1., 9.], [0., 0., 0.]],
                      [[1., 1., 2.], [4., 1., 4.]],
                      [[0., 0., 0.], [0., 0., 0.]]])
    y=np.array([[0., 2., 3.], [1., 0., 1.], [2., 2., 1.], [0., 0., 0.]])
    chrom=np.array(['X','1','X','1'])
    p=np.stack([.5*y,np.zeros_like(y),y+.25,y+1,y+2,y+3])
    return control,y,p,chrom


def test_visible_inputs_and_rotation_assignment_only():
    control,*_=sample()
    expected=[[0,1,2],[0,1,1],[2,2,2],[0,0,0]]
    np.testing.assert_array_equal(support.partition(control),expected)
    np.testing.assert_array_equal(support.partition(control[:,::-1]),expected)
    control[0,0,0]=1.e-100
    assert support.partition(control)[0,0]==1
    for invalid in [np.nan,-1.,np.inf]:
        control[0,0,0]=invalid
        with pytest.raises(ValueError):
            support.partition(control)
    with pytest.raises(ValueError):
        support.partition(np.zeros((4,2,2,3)))


def test_weight_by_observation_and_keep_exact_target_zeros():
    control,y,p,chrom=sample()
    stats=support.totals(control,y,p,chrom)
    rows=support.estimate(stats,83)
    assert rows['both_zero']['observations']==5 and rows['both_zero']['genes']==3
    assert rows['both_zero']['rotation_counts']==[3,1,1]
    assert rows['both_zero']['zero_rate']==.8
    assert rows['one_zero']['observations']==3 and rows['both_positive']['observations']==4
    for i,model in enumerate(support.MODELS):
        observed=np.abs(p[i]-y).mean()
        assert rows['all']['models'][model]['mae']['point']==pytest.approx(observed)
        pieces=sum(rows[k]['models'][model]['contribution']['point'] for k in support.BINS)
        assert pieces==pytest.approx(observed)
        assert rows['all']['models'][model]['gain']['point']==pytest.approx(observed-np.abs(p[0]-y).mean())


def test_paired_chromosome_draws_recomputed_from_gene_rotation_rows():
    control,y,p,chrom=sample()
    rows=support.estimate(support.totals(control,y,p,chrom),99)
    obs=rows['both_zero']['models']['688.zero']
    conditional,population=[],[]
    for chosen in np.random.default_rng(689).choice(['1','X'],size=(99,2)):
        ids=np.concatenate([np.flatnonzero(chrom==c) for c in chosen])
        mask=(control[ids]==0).all(1)
        margin=(np.abs(p[1,ids]-y[ids])-np.abs(p[0,ids]-y[ids]))[mask]
        conditional.append(margin.mean())
        population.append(margin.sum()/mask.size)
    np.testing.assert_allclose(obs['gain']['limits97_5'],np.quantile(conditional,[.0125,.9875]))
    np.testing.assert_allclose(obs['gain_contribution']['limits95'],np.quantile(population,[.025,.975]))
    assert rows['both_positive']['invalid_draws']>0
    assert rows['both_positive']['models']['688.zero']['gain']['limits95'] is None


def test_empty_class_has_no_conditional_mean_and_zero_contribution():
    control,y,p,chrom=sample()
    row=support.estimate(support.totals(control*0,y,p,chrom),32)['one_zero']
    assert row['observations']==0 and row['invalid_draws']==32 and row['zero_rate'] is None
    estimate=row['models'][support.NOM]
    assert estimate['mae']['point'] is None and estimate['contribution']['point']==0.
    assert estimate['contribution']['limits97_5']==[0.,0.]


def test_regional_mixture_before_absolute_value():
    labels=['regional_core','regional_mixed']+[k for k in support.MODELS if k!=support.PAIR]
    p=np.zeros((len(labels),4,3))
    p[0]=4.
    p[1]=-2.
    selected=support.select(labels,p)
    assert (selected[support.MODELS.index(support.PAIR)]==1).all()
    p[labels.index('688.zero')]=.01
    with pytest.raises(ValueError):
        support.select(labels,p)


def test_rejects_rotations_missing_or_nonfinite():
    control,y,p,chrom=sample()
    with pytest.raises(ValueError):
        support.totals(control,y[:,:2],p,chrom)
    p[0,0,1]=np.inf
    with pytest.raises(ValueError):
        support.totals(control,y,p,chrom)


def test_pooled_gain_and_all_chromosome_omissions_must_match():
    control,y,p,chrom=sample()
    stats=support.totals(control,y,p,chrom)
    rows=support.estimate(stats,83)
    expected={}
    for i,model in enumerate(support.MODELS[1:],1):
        err=np.abs(p[i]-y)-np.abs(p[0]-y)
        full=rows['all']['models'][model]['gain']
        expected[model]=dict(gain=err.mean(),loss=np.abs(p[0]-y).mean(),rival_loss=np.abs(p[i]-y).mean(),
                             lower_95=full['limits95'][0],upper_95=full['limits95'][1],
                             lower_97_5=full['limits97_5'][0],upper_97_5=full['limits97_5'][1],
                             omissions=[err[chrom!=c].mean() for c in sorted(set(chrom))])
    assert support.compare(stats,rows,expected)<1.e-10
    expected['688.zero']['omissions'][0]+=.01
    with pytest.raises(AssertionError):
        support.compare(stats,rows,expected)


def test_exact_error_sums_and_negative_gain_contributions():
    control,y,p,chrom=sample()
    stats=support.totals(control,y,p,chrom)
    rows=support.estimate(stats,83)
    for i,label in enumerate(support.MODELS):
        sums=[rows[k]['models'][label]['error_sum'] for k in support.BINS]
        assert sum(sums)==pytest.approx(np.abs(p[i]-y).sum())
        margins=[rows[k]['models'][label]['gain_sum'] for k in support.BINS]
        assert sum(margins)==pytest.approx(np.abs(p[i]-y).sum()-np.abs(p[0]-y).sum())
    assert rows['both_positive']['models'][support.PAIR]['gain_contribution']['point']<0


def test_reconcile_by_rotation_and_chromosome():
    control,y,p,chrom=sample()
    stats=support.totals(control,y,p,chrom)
    x=np.abs(p-y)
    labels=list(support.MODELS[::-1])
    order,n=np.unique(chrom,return_counts=True)
    raw=dict(chromosomes=order,counts=n,points=x.mean((1,2))[::-1],
             rotation_points=x.mean(1)[::-1].T,
             rotation_sums=np.stack([x[::-1,chrom==c].sum(1).T for c in order],axis=1))
    assert support.reconcile(stats,labels,chrom,raw)<1e-10
    raw['rotation_sums'][1,0,1]+=.2
    with pytest.raises(AssertionError):
        support.reconcile(stats,labels,chrom,raw)
