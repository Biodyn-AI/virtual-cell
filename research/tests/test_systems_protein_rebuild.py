import numpy as np
import pytest
from scripts import systems_protein_rebuild as model
from scripts import systems_protein_regret_fit as earlier
from scripts import systems_protein_regret as regret
from scripts import systems_protein_regret_run as old


def test_roster_and_direct_only():
    labels = old.prior.roster() + list(old.recent.model.METHODS) + list(regret.METHODS)
    names = model.roster(labels)
    assert len(names) == len(set(names)) == 215
    assert len(model.DIRECT) == 158
    assert names[:26] == labels[:26]
    assert names[155:158] == ['expected_joint', 'expected_local','transport_direct']
    assert names[158:184] == list(regret.METHODS)
    assert names[184:195] == labels[225:236]
    assert names[195:199] == labels[326:330]
    assert names[199:207] == labels[338:346]
    assert names[207:] == labels[363:371]
    assert 'reliability' not in names and 'attention_masked' not in names
    labels[233],labels[234]=labels[234],labels[233]
    with pytest.raises(ValueError):
        model.roster(labels)


def test_all_nested_splits_are_disjoint():
    seen=[]
    for pair in regret.PAIRS:
        outer = model.eligible(pair)
        assert len(outer) == 4 and not set(pair) & set(outer)
        for k in outer:
            inner = model.eligible(pair,k)
            assert set(inner) == set(outer)-{k}
        seen.extend(pair)
    assert seen == old.prior.SITES
    for bad in [('Stanford','Miami'), ('Stanford','Stanford')]:
        with pytest.raises(ValueError):
            model.eligible(bad)
    with pytest.raises(ValueError):
        model.eligible(regret.PAIRS[0], 'Berlin')


def test_train_receives_three_or_four_only_and_reproduces_855():
    rng=np.random.default_rng(855)
    def block(n):
        x=rng.normal(size=(6,200,n))*.04
        return x.transpose(0,2,1)@x/200
    site={k:(block(81),block(81),block(18)) for k in old.prior.SITES}
    pair=regret.PAIRS[0]
    outer=model.eligible(pair)
    recovered = model.refit_reference({k:site[k] for k in outer})
    np.testing.assert_array_equal(recovered,earlier.train(site,pair)[0])
    three = model.eligible(pair,outer[-1])
    inner=model.refit_reference({k:site[k] for k in three})
    assert inner.shape==(8,6,80) and not inner[5].any()
    assert np.max(abs(inner-recovered))>1.e-6
    with pytest.raises(ValueError):
        model.refit_reference(site)


def test_mix_denominator_uses_best_pair_and_person_weighting():
    rng = np.random.default_rng(400)
    estimates = [rng.normal(size=(7,n,6))*.1+.5 for n in (15, 44)]
    targets = [rng.normal(size=(n,6))*.1+.5 for n in (15,44)]
    grams = np.mean([model.gram(p,y) for p,y in zip(estimates,targets)],axis=0)
    _,spec=old.rank.field([str(j) for j in range(7)])
    averages = np.mean([old.rank.losses(p,y,spec) for p,y in zip(estimates,targets)],axis=(0,1))
    assert model.denominator(grams)==pytest.approx(min(averages),abs=1.e-14)
    assert model.denominator(np.tile(np.eye(3),(6,1,1)))==pytest.approx(.5)


def test_three_mixtures_exclude_every_855_direction_when_requested():
    rng=np.random.default_rng(140)
    g=rng.normal(size=(4,6,400,12))*.07
    grams=g.transpose(0,1,3,2)@g/400
    w,proof = model.blend(grams, np.r_[4:8])
    np.testing.assert_allclose(w.sum(2),1.)
    assert w.shape==(3,6,12) and w.min()>=0 and len(proof)==3
    np.testing.assert_array_equal(w[1],np.tile(w[1,0],(6,1)))
    assert not w[2,:,4:8].any()
    assert all(0<=r['upper']-r['lower']<1e-7 for r in proof)


def test_feature_order_and_prediction_shapes():
    rng=np.random.default_rng(30)
    p=.5+rng.normal(size=(158,19,6))*.05
    p -= p.mean(1,keepdims=True)-.5
    x=rng.standard_normal((19,6,280))
    c,s,d,t=model.features(x,p)
    assert c.shape==(19,6,112) and d.shape==(19,6,183)
    np.testing.assert_array_equal(c,x[:,:,:112])
    np.testing.assert_array_equal(s[:,:,:127],x[:,:,:127])
    np.testing.assert_allclose(s[:,:,127:],p[model.indices([322,323,324,325])].transpose(1,2,0)-.5)
    assert t is x
    for blk in (d,s):
        np.testing.assert_array_equal(blk[:,:,:127],x[:,:,:127])


def test_poisoned_held_records_never_indexed_and_fit_shapes():
    excluded = set()
    class Sentinel(dict):
        def __getitem__(self,k):
            assert k not in excluded
            return super().__getitem__(k)
    training = model.eligible(regret.PAIRS[0], 'Miami')
    excluded.update(set(old.prior.SITES)-set(training))
    rng = np.random.default_rng(855)
    def synthetic(d):
        return np.tile(np.eye(d),(6,1,1))*.001
    blocks=(np.eye(113)*.001, synthetic(132), synthetic(184), synthetic(281),
            (synthetic(81),synthetic(81),synthetic(18)))
    some=Sentinel({k:blocks for k in old.prior.SITES})
    parameters=model.fit(training,some)
    assert [q.shape for q in parameters]==[(11,112),(4,6,131),(8,6,183),(8,6,280),(8,6,80)]
    p=np.full((158,19,6),.5)
    x=model.features(rng.normal(size=(19,6,280)),p)
    forecasts=model.predict(p,x,parameters,blocks[-1],np.full((18,19,6),.5),np.zeros((19,6,80)))
    np.testing.assert_allclose(forecasts,.5,atol=1e-12)
    assert forecasts.shape==(215,19,6)
