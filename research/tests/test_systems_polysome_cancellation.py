"""Synthetic-only checks of study 849 accounting and chromosome resampling."""
import numpy as np
import pytest

from scripts import systems_polysome_cancellation as diag


@pytest.mark.parametrize('ties',[True,False])
def test_weighted_locations_and_spreads(ties):
    rng = np.random.default_rng(1)
    chrom = np.repeat(['A','B','C','D','E'],[3,5,4,2,7])
    x = rng.normal(size=len(chrom))
    if ties:
        x = x.round()
    blocks = diag.Blocks(chrom,80)
    locations,spreads = blocks.median_abs(x)
    for k,row in enumerate(blocks.weights):
        sample = np.repeat(x,row[np.unique(chrom,return_inverse=True)[1]])
        assert np.median(sample)==pytest.approx(locations[k])
        assert abs(sample-np.median(sample)).mean()==pytest.approx(spreads[k])
        assert sample.mean()==pytest.approx(blocks.mean(x)[k])


def test_raw_movement_fraction_and_undefined_ratios():
    blocks = diag.Blocks(np.repeat(np.arange(4),4),32)
    t = np.tile([2.,-3.,0.,1.],4)
    p = np.tile([1.,-5.,1.,-2.],4)
    obs = diag.observed(blocks,t,p)
    np.testing.assert_allclose(obs['retained'],4/6)
    np.testing.assert_allclose(obs['lost'],2/6)
    np.testing.assert_allclose(obs['T_zero'],.25)
    np.testing.assert_allclose(obs['R_median'],np.median(p-t))
    absent = diag.observed(blocks,t*0,p)
    assert diag.summary(absent['retained'])==dict(estimate=None,lower=None,upper=None)
    assert diag.summary(np.array([2.,np.nan,1.]))==dict(estimate=2.,lower=None,upper=None)


def test_same_index_artifact_and_cross_index_cancellation():
    blocks = diag.Blocks(np.repeat(np.arange(4),4),32)
    x = np.tile([-1.,1.,-1.,1.],4)
    y = np.tile([-1.,-1.,1.,1.],4)
    # P remains constant, but an independent input has no cross-index covariance.
    m = diag.moments(blocks,x,2+x*0,y,2+y*0)
    np.testing.assert_allclose(m['same_TR'],-1.)
    np.testing.assert_allclose(m['cross_TR'],0.)
    assert np.isnan(diag.transfer(m)).all()
    # With recurring input variation, 25% cross-fraction covariance and distinct offsets.
    m = diag.moments(blocks,x+2,x+1,x+4,.25*x+3)
    for key,value in dict(product=6.25,location_product=6,cross_TP=.25,
                          cross_TT=1.,cross_TR=-.75,corr_TP=1.).items():
        np.testing.assert_allclose(m[key],value)
    np.testing.assert_allclose(diag.transfer(m),.25)


def test_overshoot_sign_zero_savings_and_location():
    blocks = diag.Blocks(np.arange(6),40)
    y = np.array([1.,-2.,0.,2.,-2.,3.])
    h = np.array([-3.,-6.,4.,1.,-3.,0.])
    d = diag.penalties(blocks,h,y)
    for key,value in dict(opposite_cost=3,zero_cost=4,overshoot_cost=2,
                          savings=2,excess=7).items():
        assert d[key][0]==pytest.approx(value/6)
    for j,row in enumerate(blocks.weights):
        err = np.repeat(h-y,row)
        target = np.repeat(y,row)
        spread = abs(err-np.median(err)).mean()-abs(target-np.median(target)).mean()
        assert d['spread'][j]==pytest.approx(spread)
        assert d['location'][j]==pytest.approx(abs(err).mean()-abs(target).mean()-spread)
    common = diag.penalties(blocks,h*0+3,y*0)
    np.testing.assert_allclose(common['location'],3.)
    np.testing.assert_allclose(common['spread'],0.)


@pytest.mark.parametrize('r,q',[(2,.1),(3,1.),(5,.1)])
def test_end_to_end_and_changed_index(r,q):
    rng = np.random.default_rng(34)
    chrom = np.repeat(list('abcde'),[6,8,7,5,4])
    raw = rng.integers(1,100,size=(len(chrom),2,2,r)).astype(float)
    groups = diag.audit.folds(chrom)
    p = diag.audit.change(raw[:,:,1],groups,q)
    t = diag.audit.change(raw[:,:,0],groups,q)
    held = (p.sum(1,keepdims=True)-p)/(r-1)
    h = rng.normal(size=p.shape)
    losses = np.stack([abs(held),abs(held-h)],axis=2)
    labels = ['zero',diag.audit.NOMINEE]
    saved = dict(chromosomes=list('abcde'),mae=dict(zip(labels,losses.mean(axis=(0,1)))),
                 rotation_sums=np.stack([losses[chrom==c].sum(0) for c in 'abcde'],axis=1))
    out = diag.panel(raw,h,labels,saved,chrom,q,2,draws=20)
    assert len(out['indices'])==r and '2' in out['indices']
    assert out['gene_means']['T_abs']['estimate']==pytest.approx(abs(t.mean(1)).mean())
    assert out['averaged']['excess']['estimate']==pytest.approx((losses[:,:,1]-losses[:,:,0]).mean())
    cv = [np.cov(t[:,k],held[:,k],ddof=0)[0,1] for k in range(r)]
    assert out['averaged']['cross_TP']['estimate']==pytest.approx(np.mean(cv))
    assert out['indices']['2']['cross_TP']['estimate']==pytest.approx(cv[0])
    saved['rotation_sums'][0,1,1] += .2
    with pytest.raises(ValueError,match='rotation'):
        diag.panel(raw,h,labels,saved,chrom,q,2,draws=20)
