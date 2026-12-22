"""Study 974. Held-pair splits, reference robustness and assessment controls."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from scripts import systems_growth_consensus as m


def example():
    return pd.DataFrame({'pair':np.tile(np.arange(60).astype(str),2),
                         'site':np.repeat(['FF','FG'],60),
                         'plate':np.tile(np.arange(60)//2,2),'experiment':0})


def test_pair_and_plate_purge_and_equal_mass():
    rows = example()
    assigned = np.zeros(len(rows),int)
    for training,held in m.split(rows):
        assigned[held] += 1
        a,b = rows.iloc[training],rows.iloc[held]
        assert set(a.pair).isdisjoint(b.pair)
        assert not set(zip(a.site,a.plate))&set(zip(b.site,b.plate))
        assert not set(training)&set(held)
        w = m.balance(a)
        for site in ('FF','FG'):
            assert np.isclose(w[a.site==site].sum(),.5)
    assert (assigned==1).all()
    same = rows.assign(plate=0)
    with pytest.raises(ValueError):
        list(m.split(same))


def test_equal_pairs_with_missing_and_repeated_rows():
    r = example().iloc[[1,1,1,3,68]]
    np.testing.assert_allclose(m.balance(r),[1./12]*3+[.25,.5])


def test_objective_gradient_across_labs():
    rng = np.random.default_rng(974)
    for robust in [False,True]:
        z = rng.normal(size=(120,6))
        q = rng.normal(size=(120,4))
        w = m.balance(example())
        site = example().site.eq("FG").to_numpy()
        obj = m.objective(z,q,w,site,robust)
        assert check_grad(lambda t:obj(t)[0],lambda t:obj(t)[1],np.zeros(6))<1.e-6
        beta = m.solve(z,q,w,site,robust)
        assert np.max(abs(obj(beta)[1]))<1.e-6


def test_conflicting_residuals_block_a_large_one_sided_step():
    z = np.ones((120,1))
    e = np.tile([5.,5.,5.,-5.],(120,1))
    w = m.balance(example())
    site = example().site.eq("FG").to_numpy()
    a,b = [m.solve(z,e,w,site,robust)[0] for robust in (True,False)]
    assert 0<abs(a)<.03 and abs(b)>.5
    assert b<a<0.


def test_basis_does_not_read_targets_or_reorder_predictions():
    x = np.zeros((2,88))
    x[:,84] = [65.,100.]
    estimates = np.array([[20.,25.,30.],[80.,80.,80.]])
    features = m.design(x,np.array([[70.,90.],[70.,111.]]),np.ones((2,8)),estimates)
    assert features.shape==(2,34)
    assert (features[:,0]==1).all()
    assert features[0,6]==-1 and features[1,6]==0
    assert (abs(features)<=2.).all()
    assert (features[:,5]==[0,1]).all()


def test_masked_variants_have_precise_columns():
    assert m.INCLUDE.shape==(4,34)
    assert m.INCLUDE.sum(1).tolist()==[34,18,22,34]
    assert (m.INCLUDE[1,:18]).all() and not m.INCLUDE[2,6:18].any()
    assert m.NAMES[-1]=='consensus974' and len(set(m.NAMES))==9


def test_neural_seed_and_holdout_training():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(45,8))
    train = np.arange(20)
    val = np.arange(20,45)
    y = rng.normal(size=20)
    w = np.full(20,.05)
    a = m.network(x[train],x[val],y,w,1,steps=(2,4,6))
    b = m.network(x[train],x[val[::-1]],y,w,1,steps=(2,4,6))
    np.testing.assert_allclose(a,b[::-1],atol=1.e-6)
    assert a.shape==(25,)


def test_field_extends_previous():
    from test_systems_growth_edges import labels
    from scripts import systems_growth_consensus_score as s
    old,ix,groups = m.prior.field(labels())
    names,actual,roster = s.field(labels()+m.NAMES)
    assert len(names)==67483 and names[:len(old)]==old and names[-1]==m.NAMES[-1]
    np.testing.assert_array_equal(actual[:len(ix)],ix)
    assert not (actual[:-1]==690).any()
    for k,j in groups.items():
        np.testing.assert_array_equal(roster['968_'+k],j)
    assert [len(roster[k]) for k in ('all','singles','controls','matched','new_matched')]==[67482,366,36,325,28]


def test_gate_requires_full_and_separate_attribution():
    from scripts import systems_growth_consensus_score as s
    panels = {site+'_'+kind:dict(groups={k:dict(ci={'0.975':[.01,.03]},worst_deletion=.1)
                  for k in ['all','coverage','pooled974','no_context974','no_experts974','matched']})
              for site in ('FF','FG') for kind in ('date','single','multiple')}
    assert s.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['coverage']['ci']['0.975'][0] = 0.
    panels['FG_date']['groups']['all']['worst_deletion'] = -1.e-9
    answer = s.decide(panels)
    assert not answer['date']['attribution'] and not answer['date']['all']
    assert answer['single']['all'] and answer['multiple']['attribution']
