"""921. Tests of nested residual partitions, incomplete factors and transfer."""
import numpy as np
import pandas as pd
from scripts import systems_growth_factors as m


def test_nested_exclusion():
    split=np.repeat(np.arange(4),5)
    counts=np.zeros((4,len(split)),int)
    for k,h,fit,test in m.exclusions(split):
        assert set(split[fit])==set(range(4))-{k,h}
        assert set(split[test])=={k,h}
        counts[k,test[split[test]==h]]+=1
        counts[h,test[split[test]==k]]+=1
    np.testing.assert_equal(counts,np.arange(4)[:,None]!=split)


def test_weighted_update_is_augmented_least_squares():
    rng=np.random.default_rng(921)
    z=rng.normal(size=(11,3))
    weights=rng.random((8,11))
    weights[1]=0
    values=rng.normal(size=(8,11))
    regularization=np.array([1.,4.,4.])
    estimates,gram=m.ridge(z,values,weights,regularization)
    for w,t,b,A in zip(weights,values,estimates,gram,strict=True):
        design=np.vstack([np.sqrt(w)[:,None]*z,np.diag(np.sqrt(regularization))])
        expected=np.linalg.lstsq(design,np.r_[np.sqrt(w)*t,np.zeros(3)],rcond=None)[0]
        np.testing.assert_allclose(b,expected,atol=1.e-12)
        np.testing.assert_allclose(A,design.T@design,atol=1.e-12)


def test_incomplete_low_rank_pattern_and_missing_line():
    rng=np.random.default_rng(921)
    a=rng.normal(size=(400,2))
    b=rng.normal(size=(2,22))*6
    matrix=a@b
    matrix[rng.random(matrix.shape)<.1]=np.nan
    matrix[:,-1]=np.nan
    bias,scale,load=m.fit(matrix)
    assert np.isfinite(load).all() and scale.min()>=4
    np.testing.assert_array_equal(load[-1],0.)
    assert scale[-1]==4. and bias[-1]==0.
    assert load.shape==(22,8)
    d=np.array([[1.,2.,3.,np.nan]])
    for center,robust in [(1.,True),(1.,False)]:
        profile=m.apply(d,np.zeros(4),np.full(4,12.),np.zeros((4,8)),
                        np.array([0]),np.array([3]),np.array([center]),robust=robust)
        assert profile[0,-1]==3
        assert profile[0,4]==0.
        assert profile[0,6]>0.
        if not robust:
            np.testing.assert_allclose(profile[0,3],12*.5/4.)
            np.testing.assert_allclose(profile[0,6],6.)


def test_canonical_matching_and_repeats():
    frame=pd.DataFrame(dict(pair=['a/b']*6,line=list('abcdaa'),first=list('aaaaba'),
                           second=list('bbbbab'),dose_a=[1,1,1,1,2,2],dose_b=[2,2,2,2,1,1]))
    group,line=m.codes(frame)
    assert len(set(group[:5]))==1 and group[5]!=group[0]
    panel=m.panel(group,line,np.arange(6.))
    assert panel[group[0],line[0]]==2. and panel[group[5],line[0]]==5.
    assert np.isnan(panel[group[5],line[2]])
    swapped=frame.rename(columns={'first':'second','second':'first','dose_a':'dose_b','dose_b':'dose_a'})
    np.testing.assert_equal(group,m.codes(swapped)[0])


def test_blank_mask_hides_every_extra_feature():
    rng=np.random.default_rng(91)
    x=rng.random((41,88))
    extras=rng.random((41,10))*20
    extras[9,-1]=0.
    table=m.table(x,extras,29)
    np.testing.assert_equal(table[9,88:],0.)
    assert table[7,-1]==1.
