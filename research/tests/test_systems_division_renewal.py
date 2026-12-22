"""Synthetic traces only. Keep the two laboratories' held data out of tests."""
import itertools

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import multivariate_t

from scripts import systems_division_renewal as model
from scripts import systems_division_renewal_score as score
from scripts import systems_division_renewal_verify as replay


def cases():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(560, 30))
    x[:, 0] = np.repeat(np.arange(2, 72, 2), 16)
    x[:, 1] = rng.choice([2, 4, 17, 26, 34], size=len(x))
    x[:, [2,6]] = rng.integers(0, 2, size=(len(x),2))
    field = np.arange(len(x)) % 4
    lag = rng.integers(-1, 5, size=np.count_nonzero(x[:,0]<48))
    base = rng.uniform(.01, .5, (len(x),10))
    return x,field,lag,base


@pytest.mark.parametrize("rate", [2,4])
def test_native_bins_and_mass(rate):
    lag = np.arange(-1, 2*rate+1)
    state = model.states(lag, rate, "renewal")
    np.testing.assert_array_equal(state, np.r_[1, 0, np.repeat([2,3,4,5], rate//2)])
    assert np.all(model.states(lag,rate,"pooled_time")[2:]==2)
    assert np.all(model.states(lag,rate,"pooled_negative")[:2]==0)
    for wrong in [-2, 2*rate+1, 1.5]:
        with pytest.raises(ValueError):
            model.states(np.array([wrong]),rate,"renewal")


def test_normalized_with_training_only_half_ties():
    x = np.array([[0.,2.],[0.,3.],[1.,2.]])
    test = np.array([[0.,3.],[2.,-1.]])
    _,z = model.transform(x,test)
    np.testing.assert_allclose(z, ndtri([[1.5/4,3/4],[3.5/4,.5/4]]))
    _, extra = model.transform(x,np.vstack([test,test+5]))
    np.testing.assert_array_equal(z, extra[:2])


def test_small_classes_and_joint_likelihood():
    x,_,_,_ = cases()
    x[:, 1] = 3
    x[-1, 1] = 100
    state = np.array([0,1,1,5,0])
    prior = model.priors(x[:5],x[-2:],state,6,False)
    np.testing.assert_allclose(prior.sum(axis=1),1)
    np.testing.assert_allclose(prior[-1],(np.bincount(state,minlength=6)+.5)/8)
    z = x[:5,13:17]
    q = x[-2:,13:17]
    observed = model.evidence(z,q,state,6)
    for i in range(6):
        w = (state==i).astype(float)+32/5
        mu = np.average(z,axis=0,weights=w)
        scatter = np.cov(z.T, aweights=w, ddof=0)+.1*np.eye(4)
        expected = multivariate_t.logpdf(q,mu,scatter,df=8)
        np.testing.assert_allclose(observed[:,i]-observed[0,i],expected-expected[0],atol=1.e-11)


def test_online_isolation_and_control_shapes():
    x,f,lag,z = cases()
    q = x[:,0]>=48
    with pytest.raises(ValueError):
        model.partition(x[q],0,48)
    fit, predict = model.partition(x,24,36)
    assert np.all(x[fit,0]<=22) and np.all(x[predict,0]>=24)
    assert np.all(x[predict,0]<36)
    a = model.forward(x,lag,2,z)
    changed=lag.copy()
    changed[x[~q,0]>=24] = 0
    b = model.forward(x,changed,2,z)
    np.testing.assert_allclose(a[predict],b[predict])
    forecasts, diagnostics = model.estimate(x,f,lag,2,z)
    assert forecasts.shape==(q.sum(),7)
    assert np.all((forecasts>0)&(forecasts<1))
    assert max(v["gradient"] for v in diagnostics.values()) < 2.e-6
    x[-1,13:18]+=9
    z[-1,:]=.99
    again,_=model.estimate(x,f,lag,2,z)
    np.testing.assert_allclose(again[:-1],forecasts[:-1],atol=1.e-12)


def test_alignment_and_future_label_guard():
    x,f,lag,z = cases()
    with pytest.raises(ValueError):
        model.estimate(x,f,np.append(lag,1),2,z)
    with pytest.raises(ValueError):
        model.estimate(x,f,lag,2,z[:10])
    x[-1,0] = 72
    with pytest.raises(ValueError):
        model.estimate(x,f,lag,2,z)


def test_balanced_loss_and_direct_reconstruction():
    f = np.array([1,1,1,2,2])
    h = np.array([48,48,50,48,48])
    p = np.array([[.4,.4,.7],[.3,.5,.1],[.1,.2,.3],[.6,.6,.1],[.2,.9,.42]])
    y = np.array([1,0,0,1,0])
    baseline, candidate, chance = score.losses(f,h,y,p,[np.array([.6,.2,.7,.1,.2])])
    expected = []
    for group in [1,2]:
        g = f==group
        methods=[p[:,i] for i in range(3)]+[(p[:,i]+p[:,j])/2 for i,j in itertools.combinations(range(3),2)]
        expected.append([np.mean((v[g]-y[g])**2) for v in methods])
    np.testing.assert_allclose(baseline,expected)
    np.testing.assert_allclose(candidate,[(.4**2+.2**2+.7**2)/3,(.9**2+.2**2)/2])
    np.testing.assert_allclose(chance,[(.2**2+.6**2+.4**2+.8**2+.7**2*2)/6,(.9**2+.2**2+.8**2+.1**2)/4])


def test_exact_weighted_intervals_and_adversarial_reselection():
    loss = np.array([[0.,.6,.5],[.6,0.,.5],[.2,.2,.5]])
    candidate = np.array([.1,.1,.1])
    weights,mass=score.draws(3)
    assert mass.sum()==27
    all_means=np.array([loss[list(ids)].mean(0) for ids in itertools.product(range(3),repeat=3)])
    got=score.limits((weights@loss).min(1)-weights@candidate,mass)
    ref=all_means.min(1)-.1
    assert np.allclose(got["95"],np.quantile(ref,[.025,.975]))
    assert np.allclose(got["99375"],np.quantile(ref,[.003125,.996875]))
    assert np.allclose(got["975"],replay.intervals(ref)["975"])
    assert np.allclose(replay.exact_weights(3).sum(0),[9,9,9])
    assert np.min(ref)<0<np.max(ref)


def test_full_field_with_exact_group_reselection():
    names = [f"historical_{i}" for i in range(202)]
    names[24:26] = ["tabicl","tabdpt"]
    names[30:38] = sorted(score.OTHER)
    names[167], names[177] = "unrestricted_age","truncated_age"
    names.extend(model.NAMES[:-1])
    rng = np.random.default_rng(16)
    loss = rng.uniform(.002,.1,(3,21736))
    candidate,chance = np.full(3,.01),np.full(3,.11)
    labels, table = score.summarize(names,loss,candidate,chance)
    tests,independent,_,mass = replay.reselect(loss,chance,names,labels)
    for j,key in enumerate(tests):
        values = np.repeat(independent[4:,j],mass)-.01
        intervals = replay.intervals(values)
        np.testing.assert_allclose(table["comparisons"][key]["absolute"]["975"],intervals["975"])
    assert table["comparisons"]["local"]["brier"]>=table["comparisons"]["full"]["brier"]


def test_independent_recording_loss_replay():
    rng = np.random.default_rng(18)
    field = np.arange(60)%3
    hour = np.repeat([48,50,52],20)
    p = rng.random((60,10))
    forecast = rng.random(60)
    lag = rng.integers(-1,4,60)
    for mask,use in [("all",lag>=-1),("resolved",lag>=0)]:
        loss,own,chance = score.losses(field[use],hour[use],lag[use]>0,p[use],[forecast[use]])
        _,ref,shuffled,exact,*_ = replay.records(field,hour,lag,p,forecast,mask)
        np.testing.assert_allclose(exact,loss)
        np.testing.assert_allclose(ref,own)
        np.testing.assert_allclose(shuffled,chance)


def test_pooled_negative_has_no_interrupt_pseudocount():
    x,_,_,_ = cases()
    state = np.array([0,0,2,3])
    prior = model.priors(x[:4],x[4:5],state,6,True,pooled_negative=True)
    np.testing.assert_allclose(prior[0],np.array([2.5,0,1.5,1.5,.5,.5])/6.5)
