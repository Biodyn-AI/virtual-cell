import numpy as np
import pytest
from scipy.stats import rankdata

from scripts import systems_protein_states_cd4 as extra


def test_extract_does_not_decode_cd4(tmp_path):
    ids=np.array(['row'+str(i) for i in range(768)])
    y=np.arange(768*6).reshape(768,6).astype(np.int64)
    rows=[0,5,7,767]
    original=None
    for i in range(2):
        y[:,0]=np.iinfo(np.int64).min if i else 9000000
        path=tmp_path/f'{i}.npz'
        np.savez_compressed(path,y=y,ids=ids)
        values=extra.extract(path,extra.digest(path),ids[rows])
        np.testing.assert_array_equal(values,y[rows,1:])
        if original is not None:
            np.testing.assert_array_equal(original,values)
        original=values
    with pytest.raises(ValueError):
        extra.extract(path,extra.digest(path),ids[[5,4]])
    with pytest.raises(ValueError):
        extra.extract(path,extra.digest(path),ids[[4,4]])


def test_one_marker_effect_rejects_larger_or_unmatched_inputs():
    rng=np.random.default_rng(16)
    anchor=np.full((17,2),.5)
    extra_value=rng.integers(10,size=17)
    m=extra.effect(anchor,-.6,extra_value,np.full(17,.5))
    assert m.shape==(17,4)
    np.testing.assert_allclose(m[:,0],.5-.6*((rankdata(extra_value)-.5)/17-.5))
    np.testing.assert_allclose(m[:,1:3],.5)
    np.testing.assert_allclose(m[:,3],np.roll(m[:,0],1))
    with pytest.raises(ValueError):
        extra.effect(anchor,-.6,np.tile(extra_value[:,None],(1,2)),np.full(17,.5))
    with pytest.raises(ValueError):
        extra.effect(anchor,-.6,extra_value,np.full(16,.5))


def test_exact_omissions_and_resampling():
    loss=np.array([[.2,.3,.2,.1],[.5,.4,.6,.7],[.3,.5,.5,.5]])
    summary=extra.score(loss,1,sizes=(256,))
    for i,key in enumerate(extra.CONTROLS,1):
        row=summary[key]
        deleted=[]
        for j in range(len(loss)):
            y=np.delete(loss,j,0).mean(0)
            deleted.append(100*(y[i]-y[0])/y[i])
        np.testing.assert_allclose(row['omissions'],deleted,atol=1.e-12)
        plan=np.random.default_rng([866,1,256]).multinomial(3,[1/3]*3,256)
        sampled=np.array([np.repeat(loss,w,axis=0).mean(0) for w in plan])
        gain=sampled[:,i]-sampled[:,0]
        np.testing.assert_allclose(np.quantile(gain,[.025,.975]),row['absolute']['256']['95'],atol=1.e-13)


def test_block_calibration_excludes_held_reference_targets():
    rng=np.random.default_rng(925)
    x=rng.poisson(1.7,(3,128,5))
    y=rng.poisson(1.4,(3,128,6))
    v=extra.visible(x)
    train=np.arange(32,128)
    old=extra.trees(v[:,train],y[:,train],v[:,:32],883)
    y[:,:32]=4096
    new=extra.trees(v[:,train],y[:,train],v[:,:32],883)
    np.testing.assert_array_equal(old,new)
    query=[v[0,:46],v[1,:41],v[2,:67]]
    slopes,conditional=extra.coefficients(v,y,query)
    assert slopes.shape==(5,) and np.isfinite(slopes).all()
    for i,m in enumerate(conditional):
        assert m.shape==(len(query[i]),6)
        np.testing.assert_allclose(m.mean(0),.5,atol=1.e-13)
