"""Study 968. Verify edge extraction, exclusions, symmetry and score replays."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_edges as m


def example():
    rng = np.random.default_rng(968)
    pairs = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(4,5)]
    entries = [(a,b,i) for a,b in pairs for i in range(3 if a==1 and b==2 else 4)]
    entries += [(1,2,3),(1,9,3)]
    frame = pd.DataFrame(entries,columns=['first','second','line'])
    frame['pair'] = frame['first']*100+frame.second
    frame['experiment'] = frame['plate'] = frame.pair
    frame['dose_a'] = frame['dose_b'] = -5.
    frame[m.grid.WELLS] = np.arange(9*len(frame)).reshape(-1,9)
    raw = rng.uniform(45.,130.,size=(len(frame),2,4))
    raw[:,:,3] = -5.
    y = rng.uniform(35.,105.,size=(len(entries)-2,3,3))
    return frame,raw,y,np.array([78.,66.])


def test_partner_medians_and_prior_weight():
    # The first partner repeats, the other supplies one observation at half reliability.
    curve = np.array([[80.,60.,20.],[90.,62.,22.],[75.,52.,30.]])
    agg = m.catalog(np.array([0,0,0]),np.array([3,3,4]),curve,
                    np.array([100.,100.,75.]),2)
    single = np.array([[90.,70.,40.],[102.,65.,35.]])
    x = m.profiles(agg,np.array([0,1]),single,False)
    other = curve[2]*1.25
    expected = ((curve[0]+curve[1])/2.+.5*other+2.*single[0])/3.5
    np.testing.assert_allclose(x[0,:3],expected-single[0])
    assert np.isclose(x[0,4],np.log(2.5)) and x[0,3]>0
    np.testing.assert_array_equal(x[1],0.)
    middle = m.profiles(agg,np.array([0,1]),single,True)
    np.testing.assert_array_equal(middle[:,[0,2]],0.)


def test_same_pair_excluded_from_both_profiles_and_partner_identity_preserved():
    rows,raw,y,start = example()
    a,n,fold = m.transfer(rows,raw,y,start)
    assert a.shape==(5,2,16) and n.tolist()==[3,0]
    assert fold[-1]==-1
    change = y.copy()
    change[:3] += 12.
    b = m.transfer(rows,raw,change,start)[0]
    np.testing.assert_allclose(a[:,0,:12],b[:,0,:12])
    np.testing.assert_allclose(b[4,0,12:15]-a[4,0,12:15],12.)
    np.testing.assert_array_equal(a[2,:,12:],0.)
    np.testing.assert_array_equal(a[:,-1,12:],0.)
    # Flipping both orientation and recorded axes has no effect.
    reverse = rows.copy()
    reverse[['first','second']] = rows[['second','first']].values
    c = m.transfer(reverse,raw[:,::-1],y.transpose(0,2,1),start)[0]
    np.testing.assert_allclose(c,a,atol=2.e-11)


def test_edge_ablation_and_wrong_partner():
    rows,raw,y,start = example()
    f = m.transfer(rows,raw,y,start)[0]
    other = y.copy()
    other[:,0,0] += 45
    changed = m.transfer(rows,raw,other,start)[0]
    np.testing.assert_array_equal(f[:2],changed[:2])
    assert np.max(abs(f[-1]-changed[-1]))>1.
    raw[0,0,1] = np.nan
    with pytest.raises((ValueError,AssertionError)):
        m.transfer(rows,raw,y,start)


def test_anchor_cutoff_and_exact_names():
    labels = [a for pair in m.LEADERS for a in pair]
    values = np.arange(8).reshape(2,4)
    for count,key in (([29,30],0),([29,31],1)):
        estimate = m.anchor(labels,values,count)
        np.testing.assert_allclose(estimate,values[:,2*key:2*key+2].mean(1))



def labels():
    names = [f'legacy{i}' for i in range(673)]
    names[335:339] = ['old231.'+k for k in m.grid.GRID]
    j = 339
    for i,a in enumerate(m.grid.GRID[1:]):
        for b in m.grid.GRID[i+2:]:
            for fraction in ('','25:','75:'):
                names[j] = 'old231.'+fraction+a+'+'+b
                j += 1
    names[663] = 'geometry951'
    names[664:] = m.prior.src.NAMES
    names[327:335] = m.grid.NAMES[:8]
    return names+m.NAMES


def test_field_previous_entries_unchanged_and_matched():
    from scripts import systems_growth_edges_score as s
    previous,original,views = m.prior.field(labels()[:673])
    names,ix,groups = s.field(labels())
    assert len(names)==64225 and names[:61048]==previous and names[-1]=='edges968'
    np.testing.assert_array_equal(ix[:61048],original)
    for k,g in views.items():
        np.testing.assert_array_equal(groups['956_'+k],g)
    assert not (ix[:-1]==681).any()
    assert [len(groups[k]) for k in ('all','singles','controls','matched','new_matched')]==[64224,357,36,153,15]


def test_gate_requires_both_labs_and_all_omissions():
    from scripts import systems_growth_edges_score as s
    panels = {site+'_'+kind:dict(groups={k:dict(ci={'0.975':[.01,.03]},worst_deletion=.1)
                  for k in ['all','coverage','matched','center968','high968','shifted968','no_pair968']})
              for site in ('FF','FG') for kind in ('date','single','multiple')}
    assert s.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['coverage']['ci']['0.975'][0] = 0.
    panels['FG_date']['groups']['all']['worst_deletion'] = -1.e-9
    answer = s.decide(panels)
    assert not answer['date']['attribution'] and not answer['date']['all']
    assert answer['single']['all'] and answer['multiple']['attribution']



def test_independent_reconstruction_of_profiles_and_remainders():
    from scripts import systems_growth_edges_verify as audit
    rows,raw,y,start = example()
    rows[['a0','a1','a2','b0','b1','b2']] = raw[:,:,:3].reshape(-1,6)
    features,count,fold = m.transfer(rows,raw,y,start)
    historical,query = rows.iloc[:-2],rows.iloc[-2:]
    replay,number = audit.rebuild(historical,query,y,start,fold)
    np.testing.assert_array_equal(number,count)
    np.testing.assert_allclose(replay,features,rtol=0.,atol=2.e-9)
    with pytest.raises(AssertionError):
        audit.rebuild(historical,query,y,start,np.roll(fold,1))


def test_independent_field_membership():
    from scripts import systems_growth_edges_score as s
    from scripts import systems_growth_edges_verify as audit
    names,ix,groups = s.field(labels())
    saved,members,allowed = audit.field(labels())
    assert names==saved and list(groups)==audit.KEYS
    np.testing.assert_array_equal(ix,[(min(row),max(row)) for row in members])
    for one,two in zip(groups.values(),allowed,strict=True):
        np.testing.assert_array_equal(np.sort(one),np.sort(two))


def test_spread_cancellation_only_for_true_small_variance():
    from scripts.systems_growth_edges_verify import channel_gap
    expected = np.full((1,1,16),.0001)
    calculated = expected.copy()
    calculated[...,3] += 4.e-9
    assert 3.e-9<channel_gap(expected,calculated)<5.e-9
    calculated[...,4] += 4.e-9
    with pytest.raises(AssertionError):
        channel_gap(expected,calculated)
    calculated = expected.copy()
    calculated[...,8] += .0001
    with pytest.raises(AssertionError):
        channel_gap(expected,calculated)

