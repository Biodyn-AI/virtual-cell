"""Study 1039. Small independent dense reference calculations."""
import numpy as np
import pandas as pd
from scipy import optimize
from scripts import growth1039 as model
from scripts import growth1039_score as score
from scripts import growth1039_verify as verify


def examples():
    # The first and seventh exposures reverse drug order. The last plate is novel.
    return pd.DataFrame(dict(line=['a','a','a','b','b','b','a','c'],
        date=[1,1,1,1,2,2,1,4],experiment=[1,1,1,1,2,2,1,3],plate=[1,1,2,3,4,4,5,6],
        first=[1,1,3,2,3,4,2,8],second=[2,3,2,1,4,1,1,9],
        pair=['12','13','23','12','34','14','12','89']))


def test_sparse_joint_gram_and_predictive_overlap():
    x=model.design(examples(),6)
    assert list(x)==list(model.FACTORS)
    assert [a[7].nnz for a in x.values()]==[0]*len(x)
    for k in ('drug','line_drug','day_drug','line_day_drug'):
        np.testing.assert_array_equal(x[k][0].toarray(),x[k][6].toarray())
    assert x['plate'][6].nnz==0
    residual=np.array([-7.,60.,-12.,3.,1.,-2.])
    grams=[(a[:6]@a[:6].T).toarray() for a in x.values()]
    pairs=np.triu_indices(6,1)
    pairs_x=np.array([g[pairs] for g in grams]).T
    target=np.outer(residual,residual)[pairs]
    gram,rhs=model.moments(x,residual)
    np.testing.assert_allclose(gram,pairs_x.T@pairs_x)
    np.testing.assert_allclose(rhs,pairs_x.T@target)


def test_scales_and_updates_match_dense_oracle():
    x=model.design(examples(),6)
    y=np.array([-7.,16.,-12.,3.,1.,-2.])
    grams=[(a[:6]@a[:6].T).toarray() for a in x.values()]
    pairs=np.triu_indices(6,1)
    target=np.outer(y,y)[pairs]
    penalty=np.sqrt(1000.)
    phi=np.array([g[pairs] for g in grams]).T
    expect=optimize.nnls(np.vstack([phi,penalty*np.eye(len(grams))]),
                         np.r_[target,np.full(len(grams),penalty*.25)])[0]
    var,noise=model.scales(x,y)
    np.testing.assert_allclose(var,expect,atol=1.e-10)
    np.testing.assert_allclose(noise,max(16.,np.mean(y*y)-sum(a*g[0,0] for a,g in zip(expect,grams))))
    effects,steps=model.solve(x,y,var,noise,4)
    z=np.column_stack([np.sqrt(v)*a.toarray() for v,a in zip(var,x.values())])
    w=np.ones(6)
    for step in steps:
        u=z[:6]
        beta=np.linalg.solve((u.T*w)@u+noise*np.eye(z.shape[1]),(u.T*w)@y)
        np.testing.assert_allclose(step,beta,atol=1.e-8)
        w=np.minimum(1.,1.5*np.sqrt(noise)/np.maximum(abs(y-u@beta),1.e-12))
    np.testing.assert_allclose(effects.sum(1),z[6:]@beta,atol=1.e-8)
    state=dict(var=var,noise=noise,coef=steps)
    values,report=verify.reconstruct(verify.incidence(examples(),6),y,state,'')
    np.testing.assert_allclose(effects,values[-1].T,atol=1.e-8)
    assert report['kkt']<1.e-7


def test_previous_minima_include_previous_nominee_and_select_within_draw():
    # Previous error minus 1033 reference is a signed value for every draw.
    previous=np.array([[-2.,-1.],[2.,3.],[-1.,1.]])
    saved=np.array([[3,5],[2,4],[5,4]])
    reference=np.array([6.,4.,5.])
    errors=np.array([[4.5,6.],[6.,5.],[5.,3.]])
    loss,winner=score.select(previous,saved,reference,errors,6)
    np.testing.assert_allclose(loss,[[4.,4.5,4.,5.,4.5],[4.,4.,4.,4.,5.],[3.,3.,4.,5.,3.]])
    np.testing.assert_array_equal(winner,[[3,6,3,5,6],[5,5,5,5,7],[7,7,5,5,7]])


def test_controls_keep_candidate_out_of_mixtures():
    ix=score.control_pairs(10)
    assert ix.shape==(45,2)
    assert ix.min()==0 and ix.max()==8
    assert len(set(map(tuple,ix)))==45
    np.testing.assert_array_equal(ix[:9],np.repeat(np.arange(9)[:,None],2,axis=1))


def test_unrestricted_oracle_with_signed_slopes_and_absent_support():
    delta=np.array([-3.,2.,0.,4.,.25])
    target=np.array([9.,4.,8.,-13.,3.])
    context=np.array([0,0,1,1,2])
    w=np.array([[.2]*5,[0.,0.,1.,0.,0.],[.5,.5,0.,0.,0.]])
    optimum=score.oracle(w,target,delta,context)
    slopes=[0.,-3.,2.,-3.25,12.]
    one=np.array([w@abs(target-delta*k) for k in slopes]).min(0)
    split=sum(np.array([w@(abs(target-delta*k)*(context==j)) for k in slopes]).min(0)
              for j in np.unique(context))
    np.testing.assert_allclose(optimum,np.column_stack([one,split]))
    np.testing.assert_allclose(optimum,verify.oracle_check(w,target,delta,context))


def test_selector_rejects_nonpositive_bounds_or_any_omission():
    panels = {site+'_'+view:dict(groups={k:dict(ci={'0.975':[.01,.04]},worst_deletion=.1)
              for k in score.FIELDS+score.FIXED}) for site in ('FF','FG') for view in ('date','single','multiple')}
    panels['FF_date']['groups']['all']['worst_deletion']=0.
    panels['FG_multiple']['groups']['matched']['ci']['0.975'][0]=-.01
    result=score.decide(panels)
    assert not result['date']['all'] and not result['multiple']['matched']
    assert all(result['single'].values())


def test_score_and_replay_all_comparisons(tmp_path,monkeypatch):
    rows = examples().iloc[:6].copy()
    rng = np.random.default_rng(1039)
    y = rng.normal(size=6)
    p = rng.normal(size=(6,13))
    high = y>0.
    counts = np.arange(50,56)
    monkeypatch.setattr(score,'OUT',tmp_path/'scores')
    monkeypatch.setattr(score,'PREVIOUS',tmp_path)
    score.OUT.mkdir()
    original,reviewer = score.old.draws,verify.v.sampling
    monkeypatch.setattr(score.old,'draws',lambda r,k,n:original(r,k,120))
    monkeypatch.setattr(verify.v,'sampling',lambda r,k,n:reviewer(r,k,120))
    tags,w = score.old.omissions(rows,'date')
    weights = np.vstack([w,*original(rows,'date',120)])
    names = np.array(['conditional1033']*117692)
    names[0] = 'first'
    names[1] = 'second'
    losses = weights@np.abs(p[:,[9,11,10]]-y[:,None])
    winner = np.column_stack([losses[:,:2].argmin(1),np.ones(len(weights),int)])
    gains = np.take_along_axis(losses,winner,axis=1)-losses[:,[2]]
    points = np.full(len(names),30.)
    points[[0,1,-1]]=losses[0]
    key='test_date'
    file=tmp_path/(key+'.npz')
    np.savez(file,names=names,mae=points,groups=['all','matched'],omissions=tags,
             winners=winner,gains=gains)
    prior = dict(files={file.name:model.base.digest(file)},panels={key:dict(groups={
        k:dict(gain=gains[0,j]) for j,k in enumerate(['all','matched'])})})
    report=score.evaluate(key,rows,y,p,high,counts,prior)
    summary=dict(panels={key:report},files={file.name:model.base.digest(score.OUT/file.name)})
    check=verify.replay(key,rows,y,p,high,counts,summary,prior)
    assert max(check.values())<1.e-9
