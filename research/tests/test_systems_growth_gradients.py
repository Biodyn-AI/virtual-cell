"""1012. Synthetic tests only, including the complete contest registry."""
import numpy as np
import torch
from test_systems_growth_calibration import earlier
from scripts import systems_growth_gradients as m
from scripts import systems_growth_gradients_score as score


def test_reconstruction_is_the_direct_least_squares_solution():
    rng = np.random.default_rng(16)
    u,e = rng.normal(size=(11,9)),rng.normal(size=(11,12))
    h = np.eye(9).reshape(3,3,9)
    d = np.vstack([np.diff(h,axis=k).reshape(6,9) for k in (1,0)])
    design = np.vstack([np.eye(9),d])
    target = np.column_stack([u,e])
    expected = np.linalg.lstsq(design,target.T,rcond=None)[0].T
    np.testing.assert_array_equal(m.D,d)
    np.testing.assert_allclose(m.reconstruct(u,e),expected,atol=2.e-14)
    np.testing.assert_allclose(m.reconstruct(u,u@d.T),u,atol=2.e-14)


def test_donor_collapse_and_reversal():
    g,line,q = np.array([4,4,4,4,3]),np.array([1,1,2,3,1]),np.array([3,5,4])
    y = np.arange(45.).reshape(5,9)**2
    dep = y/5.-7.
    count,local,edges = m.summaries(g,line,q,y,dep)
    np.testing.assert_array_equal(count,[1,0,3])
    assert (local[:2]==0.).all() and (edges[:2]==0.).all()
    z = np.stack([(y[0]+y[1])/2.,y[2],y[3]])
    np.testing.assert_allclose(local[2,:,0],np.median(z,axis=0))
    np.testing.assert_allclose(local[2,:,2],np.quantile(z/5.-7.,.25,axis=0))
    np.testing.assert_allclose(edges[2,:,1],np.median(z@m.D.T,axis=0)/5.)
    _,rev,flipped = m.summaries(g,line,q,y[:,::-1],dep[:,::-1])
    n = np.concatenate([np.zeros((3,9,8)),local],axis=2)
    _,r,f = m.mask(np.zeros((3,96)),n,edges,'reverse')
    np.testing.assert_allclose(r[:,:,8:],rev)
    np.testing.assert_allclose(f,flipped)


def test_no_held_row_effect_and_no_nonfinite_gradient():
    x = np.arange(30.).reshape(5,6)
    a = m.scale(x,3)
    x[4] = -1.e7
    np.testing.assert_array_equal(a[:4],m.scale(x,3)[:4])
    net = m.Surface()
    g,n,e = torch.randn(4,96),torch.randn(4,9,12),torch.randn(4,12,2)
    u,s = net(g,n,e)
    assert u.shape==(4,9) and s.shape==(4,12)
    target = torch.randn(4,9)
    for mode in m.MODES:
        net.zero_grad()
        loss = m.objective(*net(g,n,e),target,mode)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_full_field_and_fail_on_single_omission():
    old = m.prior.src
    prev = earlier()+old.prior.src.prior.src.prior.src.NAMES+old.prior.src.prior.src.NAMES+old.prior.src.NAMES+old.NAMES
    names,ix,groups = m.prior.field(prev)
    all_names,index,new = score.field(prev+m.NAMES)
    assert len(names)==99112 and len(all_names)==103607 and all_names[:len(names)]==names
    assert all_names[-1]=='gradients1012' and index[:-1].max()==777
    np.testing.assert_array_equal(ix,index[:len(ix)])
    assert len(new)==82
    for k,i in groups.items():
        np.testing.assert_array_equal(new['1008_'+k],i)
    assert [len(new[k]) for k in ('all','singles','controls','matched','new_matched')]==[103606,454,45,5460,45]
    assert len(score.prior_winners(np.arange(32)))==14
    keys = ('all','matched',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.1,ci={'0.975':[.01,.5]}) for k in keys})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['no_steps1012']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']
