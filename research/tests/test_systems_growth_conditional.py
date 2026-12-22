"""Small line masks and analytic conditional predictions before using the historical archive."""
from pathlib import Path
import ast
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_conditional as m
from scripts import systems_growth_conditional_score as score


def test_study_label_matches_both_receipts():
    for program in (m,score):
        tree = ast.parse(Path(program.__file__).read_text())
        labels = [node.value.value for node in ast.walk(tree)
                  if isinstance(node,ast.keyword) and node.arg=='study']
        assert labels==[1033]


def test_held_line_never_among_its_own_donors():
    index = np.full((3,60),-1)
    index[0,0] = 0
    index[1,:5] = np.arange(1,6)
    index[2,:60] = np.arange(6,66)
    q,d,flip = m.episodes(np.random.default_rng(42),index,2048)
    assert flip.shape==(2048,) and .44<flip.mean()<.56
    assert (q>=0).all() and set(q)==set(range(66))
    for k,j in zip(q,d,strict=True):
        pool = j[j>=0]
        assert k not in pool and len(pool)==len(set(pool))
        assert set(pool).issubset(set(index[np.where(index==k)[0].item()]))
        assert len(pool) in (0,4,12,24,59)
    assert (d>=0).sum(1).max()==59


def test_repeated_line_orientation_and_zero_support():
    rows = pd.DataFrame(dict(line=['a','a','b','f','q'],first=['c','d','c','c','f'],
                              second=['d','c','d','d','g'],dose_a=[1,2,1,1,1],
                              dose_b=[2,1,2,2,2],pair=['cd','cd','cd','cd','fg']))
    x = np.arange(30.).reshape(5,2,3)
    y = np.arange(27.).reshape(3,3,3)
    donor,index,query,group = m.prepare(rows,x,y)
    assert (index[group[0]]>=0).sum()==2 and (index[group[1]]>=0).sum()==0
    np.testing.assert_array_equal(donor[0,:6].reshape(2,3),(x[0]+x[1,::-1])/2.)
    np.testing.assert_array_equal(donor[0,6:].reshape(3,3),(y[0]+y[1].T)/2.)
    np.testing.assert_array_equal(query,x[3:].reshape(-1,6))


def test_donor_update_against_direct_ridge_with_inactive_and_shifted_outcomes():
    rng = np.random.default_rng(42)
    params = rng.normal(size=(2,6,9,6))
    residual = rng.normal(size=(2,6,9))
    active = np.array([[True,False,True,True,False,False],[False]*6])
    for mode in ('full','isotropic','center','nopair'):
        z,cov = m.posterior(torch.tensor(params),torch.tensor(residual),torch.tensor(active),mode)
        for k in range(2):
            x,t = [*np.eye(4)],[0.]*4
            for i,j in np.ndindex(6,9):
                if not active[k,i] or mode=='nopair' or (mode=='center' and j!=4):
                    continue
                mean,h,*v = params[k,i,j]
                weight = 1. if mode=='isotropic' else .2+1.8/(1.+np.exp(-h))
                a = np.sqrt(weight*(.5 if j==4 else .0625))
                x.append(a*np.tanh(v))
                t.append(a*np.clip(residual[k,i,j]-mean,-3.,3.))
            np.testing.assert_allclose(z[k],np.linalg.lstsq(x,t,rcond=None)[0],atol=1.e-12)
            np.testing.assert_allclose(cov[k],np.linalg.inv(np.array(x).T@x),atol=1.e-12)
        changed = residual.copy()
        changed[~active] += 1000.
        repeat = m.posterior(torch.tensor(params),torch.tensor(changed),torch.tensor(active),mode)
        np.testing.assert_array_equal(repeat[0],z)


def test_orientation_average_and_missing_prior():
    rng = np.random.default_rng(77)
    donor = rng.normal(70.,20.,size=(9,15))
    index = np.full((3,60),-1)
    index[0,:5],index[1,:4] = np.arange(5),np.arange(5,9)
    q = rng.normal(70.,20.,size=(4,6))
    groups = np.array([0,2,1,2])
    net = m.encoder().double()
    a = m.infer(net,donor,index,q,groups)
    swapped = np.column_stack([donor[:,3:6],donor[:,:3],donor[:,6:].reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)])
    b = m.infer(net,swapped,index,np.roll(q,3,axis=1),groups)
    for k in a:
        np.testing.assert_allclose(a[k],b[k].reshape(-1,3,3,3).swapaxes(2,3).reshape(-1,27),atol=2.e-12)
        np.testing.assert_allclose(a[k][groups==2],a['nopair'][groups==2],atol=1.e-14)
    assert not np.allclose(a['full'],a['displaced'])


def test_standardization_uses_calibration_only():
    rng = np.random.default_rng(6)
    z = rng.normal(size=(15,10))
    a = m.scaled(z,7)
    z[7:] += 1.e5
    np.testing.assert_array_equal(a[:7],m.scaled(z,7)[:7])


def test_field_expansion_and_strict_omissions():
    from test_systems_growth_calibration import earlier
    levels = []
    lib = m.prior.src
    for _ in range(7):
        levels = lib.NAMES+levels
        lib = lib.prior.src
    prev = earlier()+levels
    names,ix,groups = m.prior.field(prev)
    all_names,index,new = score.field(prev+m.NAMES)
    assert len(names)==112897 and len(all_names)==117692 and all_names[:len(names)]==names
    assert all_names[-1]=='conditional1033' and index[:-1].max()==807
    np.testing.assert_array_equal(ix,index[:len(ix)])
    assert len(new)==100
    for k,i in groups.items():
        np.testing.assert_array_equal(new['1026_'+k],i)
    assert [len(new[k]) for k in ('all','singles','controls','matched','new_matched')]==[117691,484,45,9045,10]
    assert set(index[new['new_matched']].ravel())==set(range(804,808))
    assert len(score.prior_winners(np.arange(32)))==17
    keys = ('all','matched','new_matched','copula998',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.1,ci={'0.975':[.01,.5]}) for k in keys})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['nopair1033']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']


def test_train_small_masked_problem_is_repeatable():
    rng = np.random.default_rng(42)
    donor = rng.normal(100.,40.,size=(60,15))
    table = np.full((2,60),-1)
    table[:,:30] = np.arange(60).reshape(2,30)
    first,second = [m.train_encoder(donor,table,10330,steps=4) for _ in range(2)]
    for x,y in zip(first.parameters(),second.parameters(),strict=True):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x,y,rtol=0.,atol=0.)
    forecast = m.infer(first,donor,table,np.full((2,6),100.),np.arange(2))
    assert forecast['full'].shape==(2,27)
    assert np.isfinite(forecast['full']).all()
