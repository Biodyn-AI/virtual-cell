import numpy as np
from repeat_p21_adaptive_rank import convex_weights, percentiles, adaptive

def test_adaptation_learns_a_predictive_direction_and_local_rank_is_invariant():
    y=np.tile((np.arange(12)+.5)/12,2)
    raw=np.column_stack([y,1-y]);w=np.repeat(['A','B'],12)
    out=convex_weights(raw,y,np.full(24,1/24),np.full(2,.5),.005)
    assert out[0]>.97 and np.isclose(out.sum(),1)
    np.testing.assert_equal(percentiles((2*raw+3),w),percentiles(raw,w))


def test_matched_deletion_refits_weights_and_retains_all_receivers():
    train=np.repeat(['a','b'],12);held=np.repeat(['a','b'],5)
    y=np.tile((np.arange(12)+.5)/12,2)
    x=np.column_stack([np.ones(24),y,1-y]);q=np.tile(np.c_[np.ones(5),np.arange(5),4-np.arange(5)],(2,1))
    outputs,info=adaptive(x,q,y,train,held,['constant','native','inverted'])
    without,_=adaptive(x[:,[0,2]],q[:,[0,2]],y,train,held,['constant','inverted'])
    assert set(outputs)=={'nominee','pooled','local','uniform','pooled_winner','local_winner'}
    assert np.corrcoef(outputs['nominee'][:5],np.arange(5))[0,1]>.99
    assert info['pooled'][1]>.9 and len(without['nominee'])==len(held)


def test_complete_registered_field_has_one_held_prediction_per_calibration_cell():
    from repeat_p21_adaptive_rank import estimate
    rng=np.random.default_rng(42)
    x=rng.random((32,3));q=rng.random((6,3));raw=x[:,0]-.2*x[:,1]
    t=np.repeat('well',len(x));h=np.repeat('well',len(q));folds=np.arange(32)%4
    age=np.linspace(0,1,80);dna=np.clip((age-.25)/.45,0,1)
    states={}
    for k,target in [('intact',age),('clearance_disabled',1-age),('p53_disabled',age**2)]:
        a=np.zeros((80,7));a[:,3]=dna;a[:,5]=age;a[:,6]=target;states[k]=a
    bank,weights,oof=estimate(x,raw,q,t,h,folds,states,np.array([.4,.4,.2]))
    assert len(bank)==129 and len(oof)==93
    assert np.isfinite(np.array(list(oof.values()))).all()
    assert len(weights['intact']['members'])==len(weights['without_molecular']['members'])+1
    assert np.array(list(bank.values())).shape==(129,6)
