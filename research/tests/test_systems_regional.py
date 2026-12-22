import numpy as np
import pytest
import torch
from scipy.special import expit
from vhcell import systems_regional as model
from scripts import systems_regional as run
from scripts import systems_regional_score as scorer


def test_point_mass_logistic_against_literal_inversion():
    mean, scale, mass = [z.ravel() for z in np.meshgrid(
        [-6., -.3, 0., .3, 6.], [.1, 1., 3.], [0., .03, .3, .49, .5, 1.])]
    low, high = np.full(len(mean), -100.), np.full(len(mean), 100.)
    for _ in range(90):
        trial = (low+high)*.5
        # Compare upper tails directly. With half the mass at zero, even a
        # tiny positive tail below zero keeps the CDF strictly below one half.
        tail = (1.-mass)*expit((mean-trial)/scale)
        below = tail > np.where(trial<0., .5-mass, .5)
        low, high = np.where(below, trial, low), np.where(below, high, trial)
    np.testing.assert_allclose(model.median(mean, scale, mass), high, atol=1e-12)
    with pytest.raises(ValueError):
        model.median(mean, scale, mass+1.)


def example():
    rng = np.random.default_rng(42)
    n = 120
    raw = rng.exponential(size=(n, 2, 2, 2))
    raw[:10] = 0.
    core = rng.uniform(0., 1., size=(n, 16))
    core[::7] = np.nan
    attrs = (core, rng.random((n,19)), rng.random((n,3,64)), rng.random((n,5,16)))
    return raw, np.arange(n)%4, attrs, rng.normal(size=(n, 8))


def test_permutation_within_matched_strata():
    _, _, (core, *_), _ = example()
    groups = model.strata(core)
    ix = model.permutation(core)
    np.testing.assert_array_equal(np.sort(ix), np.arange(len(core)))
    np.testing.assert_array_equal(groups[ix], groups)
    assert np.count_nonzero(ix != np.arange(len(ix))) > len(ix)/2
    np.testing.assert_array_equal(model.permutation(core), ix)


def test_training_only_scales_and_missing_flags():
    raw, g, attr, src = example()
    x, z = model.annotations(attr, src, g!=0)
    assert z.shape == (len(g),296)
    assert x.shape == (len(g), 21+src.shape[1])
    assert np.isfinite(x).all() and np.isfinite(z).all()
    for block in (*attr,src):
        block[g==0] += 5000.
    y, w = model.annotations(attr, src, g!=0)
    np.testing.assert_array_equal(x[g!=0],y[g!=0])
    np.testing.assert_array_equal(z[g!=0],w[g!=0])


def test_auxiliary_excludes_index():
    raw, g, _, _ = example()
    for r in (2,4):
        values = np.tile(raw[:,0], (1,1,r//2)).transpose(0,2,1)
        v = np.dstack((values,values[:,:,0]-values[:,:,1]))
        delta = model.other_gap(v)
        for k in range(r):
            np.testing.assert_allclose(delta[:,k], v[:,np.arange(r)!=k,2].mean(1))


@pytest.mark.parametrize('constant', [False, True])
def test_one_rotation_prediction_and_leakage(constant, monkeypatch):
    torch.set_num_threads(1)
    raw, g, attr, src = example()
    if constant:
        raw[:,1] = raw[:,0]
    monkeypatch.setattr(model, 'SEEDS', (765,))
    monkeypatch.setattr(model, 'EPOCHS', 2)
    def predict():
        return run.fit_split(raw, g, (0,), .1, attr, src)
    first = predict()
    raw[g==0,1] += 1000.
    raw[g==0,0,:,1] += 1000.
    changed = predict()
    np.testing.assert_array_equal(first['indices'],np.flatnonzero(g==0))
    for k in model.MODES:
        assert first[k].shape == (30,2,3) and np.isfinite(first[k]).all()
        np.testing.assert_array_equal(first[k][:,0], changed[k][:,0])
    for key in ('linear','boost'):
        np.testing.assert_array_equal(first[key][:,0],changed[key][:,0])
    if constant:
        assert np.all(first['full']==0.)


def test_no_regions_has_no_dependence_on_regional_columns():
    torch.manual_seed(1)
    module = model.Distribution(8,15,12,'core').eval()
    x,y,z = [torch.randn(7,d) for d in (8,15,12)]
    torch.testing.assert_close(module(x,y,z), module(x,y,z*50.), rtol=0.,atol=0.)


def test_compare_every_mixture(tmp_path):
    p = np.random.default_rng(64).normal(size=(5,18,2))
    labels = ['688.zero','integrated','posterior','regional','foil']
    p[0] = 0.
    y = p[3]+.002
    chrom = np.repeat(list('abc'),6)
    report = scorer.score(tmp_path/'output',p,y,chrom,labels,{'earlier':labels[:3]},p[4])
    assert report['schedules']==[16384,65536]
    assert report['expanded']==35
    for omit in (None,'a','b','c'):
        mask = np.ones(18,bool) if omit is None else chrom!=omit
        losses = []
        for i in [0,1,2,4]:
            for j in [0,1,2,4]:
                for weight in [0,.25,.5,.75,1]:
                    losses.append(np.abs((weight*p[i]+(1-weight)*p[j]-y)[mask]).mean())
        for row in report['comparisons']['field']:
            assert row['rivals']==22
            actual = row['gain'] if omit is None else row['omissions']['abc'.index(omit)]
            assert actual == pytest.approx(min(losses)-.002)
    with pytest.raises(ValueError):
        scorer.score(tmp_path/'invalid',p+1,y,chrom,labels,{},p[4])


def test_inner_training_ignores_outer_high_and_other_pairs():
    raw, g, _, src = example()
    rng = np.random.default_rng(1)
    cache = {}
    for key in run.HOLDS:
        ids = np.flatnonzero(np.isin(g,key))
        cache[key] = dict(indices=ids, shared=rng.normal(size=(len(ids),2,3)),
                          **{k:rng.normal(size=(len(ids),2,3)) for k in model.MODES})
    pred, _ = run.combine(raw,g,0,.1,cache,src[:,0])
    raw[g==0,1] += 10.
    raw[g==0,0,:,1] += 5.
    altered, _ = run.combine(raw,g,0,.1,cache,src[:,0])
    assert 'regional' in pred and set(pred)==set(altered)
    for k in pred:
        np.testing.assert_array_equal(pred[k][:,0], altered[k][:,0])
    cache[0,1]['indices'] = cache[0,1]['indices'][::-1]
    with pytest.raises(AssertionError):
        run.combine(raw,g,0,.1,cache,src[:,0])


def test_historical_predictions_must_be_sealed(tmp_path):
    with pytest.raises(ValueError):
        run.read_old(tmp_path, 'Trento_primary', '0'*64, False)


def test_contract_pins_real_local_inputs():
    spec = run.contract()
    assert spec['plan']==scorer.PLAN
    assert len(spec['methods'])==173 and len(set(spec['methods']))==173
    assert {'scripts/systems_regional.py', 'src/vhcell/systems_regional.py',
            'scripts/systems_regional_score.py'} <= spec['files'].keys()
    assert len(spec['families']['earlier'])==161
