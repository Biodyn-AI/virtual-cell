"""1019. Synthetic data only. Contrast the numerical implementation with direct formulas."""
import numpy as np
from test_systems_growth_calibration import earlier
from scripts import systems_growth_persistence as m
from scripts import systems_growth_persistence_score as score


def test_student_conditioning_and_missing_partner():
    rng = np.random.default_rng(16)
    z = rng.normal(size=(5,6))
    c = rng.normal(size=(6,6))
    c = c@c.T+np.eye(6)
    ok = np.array([[True,True],[True,False],[False,True],[False,False],[True,True]])
    for mode in ('full','middle','normal','separate'):
        info = m.conditional(z,c,ok,mode)
        assert np.all(info[~ok]==0.)
        for i,j in zip(*np.where(ok)):
            s = c.copy()
            if mode=='separate':
                s[:3,3:] = s[3:,:3] = 0.
            target = 3*j+1
            keep = np.repeat(ok[i],3)
            if mode=='middle':
                keep &= np.arange(6)%3==1
            keep[target] = False
            beta = np.linalg.solve(s[keep][:,keep],s[keep,target])
            u = z[i,keep]
            expected = u@beta
            scale = s[target,target]-beta@s[target,keep]
            if mode!='normal':
                scale *= (5.+u@np.linalg.solve(s[keep][:,keep],u))/(5.+len(u))
            r = (z[i,target]-expected)/np.sqrt(scale)
            center = r/(1.+r*r/5.)
            np.testing.assert_allclose(info[i,j],[expected,np.sqrt(scale),center,r-center],atol=1.e-12)


def test_scatter_and_projection_use_no_receiving_rows():
    rng = np.random.default_rng(1019)
    s = rng.normal(100.,10.,size=(38,6))
    s[36,1] = s[36,4]
    h = rng.normal(0.,8.,size=(38,2,6))
    h[:,:,4:] = np.abs(h[:,:,4:])
    h[37] = 0.
    p = rng.normal(70.,5.,size=(38,10))
    w = np.ones(30)/30
    z = m.normalize(h)
    ok = h[:,:,4]>0
    c = m.scatter(z,w,ok,8)
    np.testing.assert_allclose(c,np.roll(c,(3,3),(0,1)),atol=1.e-14)
    direct = np.vstack([z[:30],z[:30, [3,4,5,0,1,2]]])
    np.testing.assert_allclose(m.scatter(z,w,ok,0),direct.T@direct/60.+.05*np.eye(6))
    for mode in m.MODES:
        raw = m.features(s,h,z,c,mode)
        np.testing.assert_allclose(raw,m.features(np.roll(s,3,1),h[:,::-1],np.roll(z,3,1),c,mode),atol=1.e-12)
        a,b = m.design(p,s,raw,w,ok,mode)
        assert (a[-1]==0.).all()
        alt = raw.copy()
        alt[30:] += 1.e3
        anew,bnew = m.design(p,s,alt,w,ok,mode)
        np.testing.assert_array_equal(b,bnew)
        np.testing.assert_array_equal(a[:30],anew[:30])
    z[30:] += 50.
    np.testing.assert_array_equal(c,m.scatter(z,w,ok,8))


def test_full_field_and_fail_on_single_omission():
    old = m.prior.src.prior.src
    prev = earlier()+old.prior.src.prior.src.prior.src.NAMES+old.prior.src.prior.src.NAMES+old.prior.src.NAMES+old.NAMES+m.prior.src.NAMES
    names,ix,groups = m.prior.field(prev)
    all_names,index,new = score.field(prev+m.NAMES)
    assert len(names)==103607 and len(all_names)==108202 and all_names[:len(names)]==names
    assert all_names[-1]=='persistence1019' and index[:-1].max()==787
    np.testing.assert_array_equal(ix,index[:len(ix)])
    assert len(new)==88
    for k,i in groups.items():
        np.testing.assert_array_equal(new['1012_'+k],i)
    assert [len(new[k]) for k in ('all','singles','controls','matched','new_matched')]==[108201,464,45,6555,10]
    assert set(index[new['new_matched']].ravel())==set(range(784,788))
    assert len(score.prior_winners(np.arange(32)))==15
    keys = ('all','matched','new_matched','copula998',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.1,ci={'0.975':[.01,.5]}) for k in keys})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['historical1019']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']
