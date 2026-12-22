import numpy as np
from repeat_p21_external_score import field_metrics,harvard_draws


def test_metric_direction_ties_and_native_percentiles():
    y=np.array([0.,0.,4.,5.]);v=np.column_stack([y,-y,np.ones(4)])
    corr,mae,conc=field_metrics(y,v)
    np.testing.assert_allclose(corr,[1.,-1.,0.])
    np.testing.assert_allclose(conc,[11/12,1/12,.5])
    assert np.isfinite(mae).all()


def test_harvard_bootstrap_weights_wells_equally_despite_different_field_counts():
    field=np.array([[0.,2.],[0.,2.],[4.,0.]])
    rng=np.random.default_rng(42)
    a=harvard_draws(field,np.array(['B','B','C']),1200,rng,conditional=True)
    np.testing.assert_allclose(a,np.tile([2.,1.],(1200,1)))


def test_supplementary_designated_method_has_its_own_rank(tmp_path):
    from repeat_p21_external_score import evaluate
    names=np.array(['convex_intact','new_candidate'])
    ids=np.array(list('abcdef'));values=np.arange(6.)
    np.savez(tmp_path/'zurich_frozen.npz',ids=ids,fields=np.array(['one']*6),names=names,values=np.column_stack([values,-values]))
    target=tmp_path/'endpoint.npz';np.savez(target,ids=ids,target=values,observed=np.ones(6,bool))
    scored,_=evaluate(tmp_path,'zurich',target,'new_candidate',{})
    assert scored['nominee']=='new_candidate' and scored['rank']==2 and scored['gain']==-2.
