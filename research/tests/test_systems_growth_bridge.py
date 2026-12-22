"""1026. Independent small examples for the support model and exact competition."""
import numpy as np
from test_systems_growth_calibration import earlier
from scripts import systems_growth_bridge as m
from scripts import systems_growth_bridge_score as score


def test_saturated_states_swap_and_fractional_overlap():
    raw = np.array([[[100.,100.,100.],[100.,100.,100.]],
                    [[-60.,-60.,-60.],[125.,125.,125.]],
                    [[5.,25.,5.],[90.,90.,90.]]])
    x = m.states(raw)
    np.testing.assert_array_equal(x,m.states(raw[:,::-1]))
    np.testing.assert_allclose(x.sum(1),1.)
    np.testing.assert_allclose((x*x).sum(1),[.52,1.,.55**2+.45**2])
    np.testing.assert_array_equal(m.baseline(raw),[100.,-60.,22.5])


def test_pair_centering_is_support_only_and_strict():
    growth = np.array([0.,8.,16.,3.])
    observed = m.votes(growth,np.array([12,12,12,7]))
    np.testing.assert_allclose(observed[:,0],[-8./15.,0.,8./15.,0.])
    np.testing.assert_array_equal(observed[:,1:],[[1,0,0,0,0],[1,1,0,0,0],
                                                 [1,1,1,0,0],[1,1,0,0,0]])


def test_pooled_matches_direct_pairwise_kernel_with_unseen_level():
    rng = np.random.default_rng(108)
    groups = np.array([0,2,2,0,1,0,0,2,3,7])
    h = rng.dirichlet(np.ones(16),size=10)
    y = rng.normal(size=(6,6))
    expected = []
    for row in range(6,len(h)):
        w = (groups[:6]==groups[row])*(.1+.9*h[:6]@h[row])
        expected.append(w@y/(5.+w.sum()))
    np.testing.assert_allclose(m.pool(groups,h,y),expected,atol=1.e-14)
    np.testing.assert_allclose(m.pool(groups,np.ones((10,1)),y)[0],y[[0,3,5]].sum(0)/8.)
    assert np.all(m.pool(groups,h,y)[-1]==0.)


def test_missing_day_and_control_design():
    a,b = np.ones((3,6)),np.full((3,6),2.)
    b[0] = 0.
    z = {'line':a,'day':b,'counts':np.array([0,2,5])}
    full = m.features(z,'full')
    np.testing.assert_array_equal(full[0],np.r_[np.full(6,5.),np.zeros(6)])
    np.testing.assert_array_equal(full[:,[0,6]],m.features(z,'meanvote'))
    np.testing.assert_array_equal(full[:,:6],m.features(z,'timeless'))
    np.testing.assert_array_equal(5.*b,m.features(z,'daily'))


def test_full_field_and_fail_on_single_omission():
    old = m.prior.src.prior.src.prior.src
    prev = earlier()+old.prior.src.prior.src.prior.src.NAMES+old.prior.src.prior.src.NAMES+old.prior.src.NAMES+old.NAMES+m.prior.src.prior.src.NAMES+m.prior.src.NAMES
    names,ix,groups = m.prior.field(prev)
    all_names,index,new = score.field(prev+m.NAMES)
    assert len(names)==108202 and len(all_names)==112897 and all_names[:len(names)]==names
    assert all_names[-1]=='bridge1026' and index[:-1].max()==797
    np.testing.assert_array_equal(ix,index[:len(ix)])
    assert len(new)==94
    for k,i in groups.items():
        np.testing.assert_array_equal(new['1019_'+k],i)
    assert [len(new[k]) for k in ('all','singles','controls','matched','new_matched')]==[112896,474,45,7750,10]
    assert set(index[new['new_matched']].ravel())==set(range(794,798))
    assert len(score.prior_winners(np.arange(32)))==16
    keys = ('all','matched','new_matched','copula998',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.1,ci={'0.975':[.01,.5]}) for k in keys})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['timeless1026']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']
