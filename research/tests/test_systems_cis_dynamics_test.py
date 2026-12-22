"""Study 748. Eligibility, chromosome inference and end-to-end masking on small panels."""
import numpy as np
import pytest
from scripts import systems_cis_dynamics_test as sc


def test_no_nominee_mixtures_or_cross_version_leak():
    names,spec,g = sc.field([str(i) for i in range(102)]+sc.NEW)
    assert len(spec)==len(names)==26467
    assert {k:len(v) for k,v in g.items()}==dict(field=26070,single=132,historical=15555,
        current=1335,hybrid=9180,controls=145,own_pairs=396)
    assert set(g['field'])==set(g['current'])|set(g['historical'])|set(g['hybrid'])
    for k,v in g.items():
        assert all((sc.NOMINEE in names[i])==(k=='own_pairs') for i in v)
    assert [names[i] for i in g['controls'][:10]]==[n for n in sc.NEW if n in sc.CONTROLS]
    assert all(('747.' in names[i]) for i in g['current'])
    assert all(('747.' not in names[i]) for i in g['historical'])
    assert sc.repeat([dict(comparison='current',gain=1.)])
    assert not sc.repeat([dict(comparison='hybrid',gain=1.)])


def test_axes_and_sign_diagnostics():
    signed = np.array([True,False,True,False])
    paired = np.array([True,True,False,False])
    masks = sc.axes(signed,paired)
    assert masks['coding'].all()
    np.testing.assert_equal(masks['modeled'],signed)
    np.testing.assert_equal(masks['added'],[False,True,False,False])
    np.testing.assert_equal(masks['remaining'],[False,False,False,True])
    r = sc.metrics(np.array([1.,np.nan,-2.,0.]),np.array([.5,90.,2.,0.]))
    assert r['observations']==3 and r['matched_sign']==1 and r['opposite']==1
    assert r['mae']==1.5 and r['ties']==1


def test_panel_selection_and_reselection_on_synthetic_data():
    rng = np.random.default_rng(16)
    n = 20
    chrom = np.repeat(['1','2','X','8'],5)
    y,p = rng.normal(size=(n,2)),rng.normal(size=(133,n,2))
    y[0,1] = np.nan
    individuals = [str(i) for i in range(102)]+sc.NEW
    labels,spec,g = sc.field(individuals)
    v,nobs,roster = sc.sums(y,p,chrom,np.ones(n,bool),
                             [np.array([0]),np.array([1])],spec)
    assert nobs.sum()==39
    pairs = sc.contrasts(v,nobs,labels,individuals,g,30)
    for model,comparison in [(sc.NOMINEE,'field'),(sc.NOMINEE,'current'),
                             ('747.coupled','747.no_dynamic')]:
        row = next(r for r in pairs if r['model']==model and r['comparison']==comparison)
        idx = labels.index(model)
        group = g[comparison] if comparison in g else [labels.index(comparison)]
        def gain(keep):
            mean = np.mean(v[:,keep].sum(1)/nobs[:,keep].sum(1)[:,None],0)
            return min(mean[group])-mean[idx]
        assert row['gain']==pytest.approx(gain(np.ones(len(roster),bool)))
        np.testing.assert_allclose(row['omissions'],[gain(np.arange(len(roster))!=i)
                                                   for i in range(len(roster))],atol=1.e-13)


def test_primary_gate_excludes_reversals_or_failed_omission():
    good = dict(gain=1.,lower_97_5=.1,upper_97_5=2.,omissions=[.5,.1])
    unclear = dict(gain=-.1,lower_97_5=-.25,upper_97_5=.1,omissions=[-.2,.03])
    assert sc.pass_rule([good],[good],[good,unclear])
    assert not sc.pass_rule([good],[good,unclear],[good])
    assert not sc.pass_rule([good],[dict(good,omissions=[.1,0.])],[good])
    assert not sc.pass_rule([good],[good],[good,dict(unclear,upper_97_5=-.02)])
