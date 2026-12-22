"""Manchester controls use synthetic sources only. No receiving data."""
from pathlib import Path

import numpy as np
import pytest

from scripts import systems_manchester_controls as model
from vhcell import systems_mixture


def synthetic(n=68):
    rng = np.random.default_rng(6230)
    genes = np.array([f'g{i}' for i in range(n)])
    assays = {}
    maps = {}
    for key,clock in [(model.K,[15,40,90,180,300]),(model.ST,[30,60,120]),
                      (model.EX,[20,40,60,120,240])]:
        # Study 611 requires at least 50 complete curves below its precision cutoff.
        assays[key] = (genes,np.array(clock),rng.normal(0,.10,(n,len(clock))))
        maps[key] = np.full(n,1. if key==model.K else .65)
    anchor = rng.normal(0,.2,n)
    anchor[:10] = np.nan
    technical = np.full((n,6),.04)
    return assays,maps,np.linspace(30.,400.,n),anchor,technical


def test_frozen_plan_and_roster():
    assert model.digest(model.REPO/model.FILES[0])==model.PLAN
    assert len(model.NAMES)==len(set(model.NAMES))==48
    assert all(name.startswith('ref_') for name in model.NAMES)


def test_open_boundary_rejects_manchester_and_unselected_programs():
    paths = map(Path,['/rna','/extra','/reference','/raw','/out'])
    check = model.access(*paths)
    for name in ['/rna/score_only/GSE69822.npz','/extra/score_only/GSE14987.npz',
                 '/reference/tables/GPL5188_MU.npz','/out/Manchester/E-MTAB-9881.npz']:
        check('open',(name,))
    for name in ['/other/score_only/GSE69822.npz','/extra/score_only/GSE282654.npz',
                 '/reference/tables/GPL5188_VT.npz','/extra/score_only/GSE152409.npz',
                 '/anything/score_only/E-MTAB-9881.npz','/source/2026-11-19-gupta-nuclear/whole-libraries/file.gz',
                 '/other/2026-12-18-systems-manchester/registration.json','/other/E-MTAB-5370.tsv']:
        with pytest.raises(PermissionError):
            check('open',(name,))


def test_clock_interpolation_origin_final_hold_and_empty():
    t = np.array([60.,120.])
    y = np.array([[2.,np.nan],[np.nan,2.],[np.nan,np.nan]])
    forecast = model.interpolate(y,t,np.array([30.,90.,180.]))
    np.testing.assert_array_equal(forecast,[[1.,2.,2.],[.5,1.5,2.],[0.]*3])


def test_group_and_kinetic_controls_against_literal_600():
    training,gains,half,anchor,technical = synthetic()
    for labels,t,y in training.values():
        y[0] = np.nan
    values = model.conventional(training,gains,half,anchor,technical)
    assert len(values)==40
    for v in values.values():
        assert v.shape==(len(half),3) and np.isfinite(v).all()
        np.testing.assert_allclose(v[0],0.,atol=1.e-13)
    expected = []
    for key in [model.K,model.ST,model.EX]:
        g,t,y = training[key]
        expected.append(np.array([np.interp(model.QUERY,np.r_[0,t],np.r_[0,row]) for row in y[1:]]))
    np.testing.assert_allclose(values['ref_pooled_linear'][1:],.5*expected[0]+.25*(expected[1]+expected[2]))
    for use_null,method in [(True,'kinetic'),(False,'nonnull')]:
        kinetic = systems_mixture.predict(dict(zip(labels,half)),[training[model.K]],labels,
                                          model.QUERY,use_null=use_null)
        np.testing.assert_allclose(values['ref_kiselev_'+method],kinetic,rtol=0.,atol=1e-13)


def test_regr_features_exclude_entire_label_program_and_precisions():
    training,gains,half,anchor,technical = synthetic()
    fit = np.arange(len(half))%2==1
    x,y = model.examples(training,gains,half,anchor,technical,fit,[model.ST,model.EX],[model.K])
    training[model.K][2][0,0] += 5.
    technical *= 100.
    x2,y2 = model.examples(training,gains,half,anchor,technical,fit,[model.ST,model.EX],[model.K])
    np.testing.assert_array_equal(x,x2)
    assert np.any(y[0]!=y2[0])
    x,y = model.examples(training,gains,half,anchor,technical,fit,[model.K],[model.ST,model.EX])
    for key in [model.ST,model.EX]:
        training[key][2][:5] += 1.
    x2,y2 = model.examples(training,gains,half,anchor,technical,fit,[model.K],[model.ST,model.EX])
    np.testing.assert_array_equal(x,x2)
    assert np.any(y!=y2)


def test_crossfit_labels_and_anchor_ablation():
    args = synthetic(160)
    training,gains,half,anchor,technical = args
    focus = np.flatnonzero(model.groups(len(half))==0)
    baseline = model.regression(*args)
    assert len(baseline)==8
    for row in baseline.values():
        assert row.shape==(len(half),3) and np.isfinite(row).all()
    training[model.K][2][focus] = 100
    changed = model.regression(*args)
    for name in baseline:
        if name.startswith('ref_to_kiselev_'):
            np.testing.assert_array_equal(baseline[name][focus],changed[name][focus])
    anchor[:] = 100
    changed_again = model.regression(*args)
    for name in baseline:
        if name.endswith('_no_anchor'):
            np.testing.assert_array_equal(changed[name],changed_again[name])


def test_unknown_source_and_ambiguous_genes_rejected():
    args = synthetic()
    args[0]['unexpected'] = args[0][model.K]
    with pytest.raises(ValueError):
        model.predict(*args)
    args = synthetic()
    args[0][model.K][0][0] = args[0][model.K][0][1]
    with pytest.raises(ValueError):
        model.predict(*args)
