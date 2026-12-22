"""1008. Synthetic controls, fallback, score decisions and competition identities."""
import numpy as np
from test_systems_growth_calibration import earlier
from scripts import systems_growth_absence as m
from scripts import systems_growth_absence_score as score


def test_training_contrast_and_regularization():
    rng = np.random.default_rng(349)
    a,b,y = rng.normal(size=(3,62))
    x = np.c_[np.ones(62),rng.normal(size=(62,5))]
    w = rng.random(62)
    w /= w.sum()
    target = np.array([(abs(z-i)-abs(z-j))/max(abs(i-j),1.) for i,j,z in zip(a,b,y)])
    expected = np.linalg.lstsq(np.vstack([x*np.sqrt(w[:,None]),np.sqrt(.02)*np.eye(6)[1:]]),
                               np.r_[np.sqrt(w)*target,np.zeros(5)],rcond=None)[0]
    np.testing.assert_allclose(m.learn(x,w,y,a,b),expected)


def test_disagreement_and_unsupported():
    default = np.array([3.,8.,9.,0.,12.,15.])
    proxy = np.full(6,5.)
    rival = np.array([4.,9.,10.,1.,14.,20.])
    valid = np.array([True,True,False,True,True,True])
    margin = np.array([1.,.5,.9,1.,-.1,5.])
    np.testing.assert_array_equal(m.apply(default,proxy,rival,valid,margin,'full'),[3.,8.5,9.,0.,12.,20.])
    np.testing.assert_array_equal(m.apply(default,proxy,rival,valid,margin,'direct'),[4.,9.,9.,1.,14.,20.])
    np.testing.assert_array_equal(m.apply(default,proxy,rival,valid,margin,'hard'),[3.,9.,9.,0.,12.,20.])
    np.testing.assert_array_equal(m.apply(default,proxy,rival,valid,margin,'unguarded'),[4.,8.5,9.,1.,12.,20.])


def test_inputs_are_local_and_symmetric():
    rng = np.random.default_rng(2520)
    x = rng.normal(100.,15.,size=(31,6))
    v = rng.random((31,3,4))
    n = rng.integers(54,60,size=31)
    a,b = rng.normal(70.,12.,size=(2,31))
    for mode,width in [('full',29),('count',13),('rotated',29),('basic',9),('no_high',22),('linear',14)]:
        z = m.design(x,n,v,a,b,mode)
        assert z.shape==(31,width)
        np.testing.assert_allclose(z,m.design(x[:,[3,4,5,0,1,2]],n,v,a,b,mode))
        np.testing.assert_allclose(z[:1],m.design(x[:1],n[:1],v[:1],a[:1],b[:1],mode))
    y = v.copy()
    y[:,1] = v[:,2]
    np.testing.assert_array_equal(m.design(x,n,y,a,b,'full'),m.design(x,n,v,a,b,'rotated'))


def test_full_field():
    prev = earlier()+m.prior.src.prior.src.prior.src.NAMES+m.prior.src.prior.src.NAMES+m.prior.src.NAMES
    names,ix,groups = m.prior.field(prev)
    all_names,index,new = score.field(prev+m.NAMES)
    assert len(names)==94717 and len(all_names)==99112 and all_names[:len(names)]==names
    assert all_names[-1]=='absence1008' and index[:-1].max()==767
    np.testing.assert_array_equal(ix,index[:len(ix)])
    assert len(new)==76
    for k,i in groups.items():
        np.testing.assert_array_equal(new['1003_'+k],i)
    assert [len(new[k]) for k in ('all','singles','controls','matched','new_matched')]==[99111,444,45,4465,45]
    assert len(score.prior_winners(np.arange(32)))==13


def test_reselection_veto():
    checks = ('all','matched','copula998','challenger',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.01,ci={'0.975':[.01,.5]}) for k in checks})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['challenger']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']
