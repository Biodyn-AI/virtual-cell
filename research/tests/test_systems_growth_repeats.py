"""1016. Synthetic designs, drift, posterior moments and blocked resampling."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scripts import systems_growth_repeats_data as d
from scripts import systems_growth_repeats as m
from scripts import systems_growth_repeats_score as score


def test_linked_dates_and_exclusions():
    tab = pd.DataFrame(dict(date=['a','b','b','c','d'],ex=['1','1','2','2','3']))
    np.testing.assert_array_equal(d.clock(tab),['a','a','a','a','d'])
    t = pd.DataFrame(dict(g=[0,0,0,1,1,1,2],day=['a','b','c','a','b','d','e'],
                          drug=['x']*3+['y']*3+['z'],line=['A']*3+['B']*3+['C'],
                          date=list('abcabde'),hide=[0,0,1,0,0,1,0]))
    t['fold']=t.drug.map(d.drugfold)
    i,j = d.matches(t,True)
    np.testing.assert_array_equal(i,[0,1,3,4])
    np.testing.assert_array_equal(j,[2,2,5,5])
    a,b = d.matches(t,False)
    np.testing.assert_array_equal(a,[0,1,3,4])
    np.testing.assert_array_equal(b,[1,0,4,3])


def test_scalar_posterior():
    z = np.array([3.,4.,5.])
    count = np.array([len(z)])
    sums = np.array([[z.sum()]])
    products = np.array([[[z@z]]])
    state = (np.ones(1),np.array([[1.]]),np.array([[[4.]]]),np.array([[[3.]]]))
    r,mu,sigma = m.posterior(count,sums,products,state)
    np.testing.assert_allclose(r,1.)
    np.testing.assert_allclose(sigma,.8)
    np.testing.assert_allclose(mu,.8*(.25+4.))
    raw = m.predict(count,sums,products,state)
    np.testing.assert_allclose(raw[:,0],100.+25.*np.sinh(3.4))
    np.testing.assert_allclose(raw[:,1],ndtr((3.4-np.arcsinh(.4))/np.sqrt(3.8)))


def test_statistics_fit_and_history():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(90,3))
    group = np.repeat(np.arange(30),3)
    state = m.statistics(x,group)
    for k in range(30):
        v=x[group==k]
        np.testing.assert_allclose(state[1][k],v.sum(0))
        np.testing.assert_allclose(state[2][k],v.T@v)
    fit = m.fit(*state,5,False)
    assert np.all(np.linalg.eigvalsh(fit[2])>0.)
    assert np.isfinite(m.predict(*state,fit)).all()
    table = pd.DataFrame(dict(g=group,hide=0,fold=group%4,day=np.arange(90),date=np.arange(90).astype(str)))
    i,j = d.matches(table,False)
    h = m.history(table,x,i,j)
    for row,(a,b) in enumerate(zip(i,j,strict=True)):
        other = x[(group==group[a])&~np.isin(np.arange(len(x)),[a,b])]
        np.testing.assert_allclose(h[0][row],len(other))
        np.testing.assert_allclose(h[1][row],np.median(other,0))
        np.testing.assert_allclose(h[2][row],0.)


def test_reselection_and_balancing():
    g = np.array([1,1,2])
    np.testing.assert_allclose(score.balance(g),[.25,.25,.5])
    p = np.zeros((3,16))
    p[:,0] = [1.,2.,3.]
    p[:,1] = -p[:,0]
    names,values,groups = score.roster(p)
    assert values.shape==(3,121)
    assert names[-1]=='repeat1016' and len(groups['all'])==120 and len(groups['conventional'])==55
    assert len(groups['matched'])==15
    assert ((values[:,16-1])==0.).all()
    labels,weights = score.deletions(g,np.array([[0,1],[1,1],[1,0]]),['a','b'])
    assert len(labels)==5
    np.testing.assert_allclose(weights[1],[0.,.5,.5])
    np.testing.assert_allclose(weights.sum(1),1.)


def test_prediction_bank_invariant_to_hidden_b(tmp_path,monkeypatch):
    group = np.repeat(np.arange(32),5)
    time = np.tile(np.arange(5),32)
    t = pd.DataFrame(dict(g=group,fold=group%4,day=time,date=time.astype(str),hide=(time==4).astype(int),
                          drug=group.astype(str),line=(group%7).astype(str)))
    t[d.READ] = np.random.default_rng(108).normal(100.,29.,size=(len(t),3))
    monkeypatch.setattr(m,'OUT',tmp_path)
    for name,value in [('masked',np.nan),('poison',-1.e6)]:
        t.loc[t.hide==1,d.READ] = value
        m.issue(name,t)
    with np.load(tmp_path/'masked.npz') as first,np.load(tmp_path/'poison.npz') as second:
        for key in ('A','B','bank'):
            np.testing.assert_array_equal(first[key],second[key])
        assert first['bank'].shape==(128,16,2)
