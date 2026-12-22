import numpy as np
import pytest

from scripts import repeat_pooled_fit as fitter
from scripts.repeat_sparse_calibration import fit, grams
from scripts.repeat_sparse_distill import new_model
from scripts.repeat_pooled_learning import adapted


def test_nested_features_do_not_mutate_starting_design():
    base = np.full((5,6,64),.25)
    original = {'location':base*(1-base)}
    net = {k:base+i*.04 for i,k in enumerate(('student','continued','contextual','stable_contextual','spectrum_contextual'))}
    terms = fitter.augment(base,original,net)
    assert list(original)==['location']
    assert len(terms)==10
    np.testing.assert_allclose(terms['continuation'],.04)
    np.testing.assert_allclose(terms['pooled_effect_mean'],.04)
    np.testing.assert_allclose(terms['pooled_shift_shape'],.02)


def test_nested_fit_matches_refit_and_omits_all_of_one_study():
    rng = np.random.default_rng(433)
    names = [str(i) for i in range(40)]
    y = rng.integers(10,size=(4,6))
    base = np.full((4,6,64),.5)
    terms = {name:rng.normal(size=base.shape) for name in names}
    full = grams(base,terms,y)
    reduced = grams(base,{name:terms[name] for name in names[:31]},y)
    groups = {k:[full] for k in fitter.SITES}
    before = fitter.estimate(names,groups)
    assert len(before['deploy']['refit'])==31
    assert len(before['deploy']['continued_refit'])==34
    assert len(before['deploy']['pooled'])==40
    np.testing.assert_allclose(list(before['deploy']['refit'].values()),
                               list(fit(names[:31],{'other':[reduced]}).values()),atol=1.e-10)
    groups['MGB'] = [full*2]
    after = fitter.estimate(names,groups)
    assert before['omitted']['MGB']==after['omitted']['MGB']
    assert before['deploy']!=after['deploy']
    with pytest.raises(ValueError):
        fitter.estimate(names,{'alone':[full]})


def test_contextual_models_only_consume_the_thirteen_marker_packet():
    rng = np.random.default_rng(59)
    sample = {'x':rng.integers(20,size=(128,7)),'y':rng.integers(20,size=(128,6)),
              'query':rng.integers(20,size=(21,7))}
    networks = {mode+'_'+k:net for mode in ('stable','spectrum')
                for k,net in [('continued',new_model()),('contextual',adapted(new_model()))]}
    outputs = fitter.additional(networks,sample)
    assert len(outputs)==6 and outputs['contextual'].shape==(21,6,64)
    assert outputs['continued'].dtype==np.float32
    assert np.isfinite(outputs['contextual']).all()
    np.testing.assert_array_equal(outputs['contextual'],(outputs['stable_contextual']+outputs['spectrum_contextual'])/2)


def test_preexisting_estimate_uses_only_historical_fit():
    prior = dict(omitted={'Newcastle':'MGB only','MGB':'Newcastle only'},deploy='both')
    assert fitter.previous(prior,'Newcastle')=='MGB only'
    assert fitter.previous(prior,'MGB')=='Newcastle only'
    assert fitter.previous(prior,'Chongqing')=='both'
    assert fitter.previous(prior,'HCC')=='both'


def test_nominee_pair_contrasts_use_last_score_after_pair_insertion():
    from scripts.repeat_surface_confirmation import ordered_loss
    names = ['continued','contextual','observed','stable_continued','stable_contextual',
             'spectrum_continued','spectrum_contextual','sparse','refit','continued_refit','pooled']
    rng = np.random.default_rng(6250)
    y = rng.integers(30,size=(5,6))
    losses = np.stack([ordered_loss(np.sort(rng.random((len(names),5,6,64)),axis=-1),y)
                       for _ in range(8)])
    summary = fitter.summary(names,losses)
    assert not np.isclose(losses[:,len(names)-1].mean(),losses[:,-1].mean())
    for name in ('sparse','refit','continued_refit'):
        comparison = summary['pairs']['pooled_vs_'+name]
        assert np.isclose(comparison['loss'],summary['primary']['loss'],atol=1.e-14,rtol=0.)
        assert np.isclose(comparison['rival_loss'],losses[:,names.index(name)].mean())
