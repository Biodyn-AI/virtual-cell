"""Small synthetic rosters exercise the direct promoter comparison design."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from scripts import systems_promoters_score as sc
from vhcell.systems_field import build_field


def test_separate_fields_contain_all_and_only_their_own_pairs():
    former = ['zero'] + [f'old{i}' for i in range(42)]
    existing = former + ['625.full'] + [f'625.m{i}' for i in range(13)]
    names, spec = build_field(existing + ['637.'+m for m in sc.MODES])
    sets = sc.subsets(names,spec,former,existing)
    assert len(names)==7740
    assert {k:len(v) for k,v in sets.items()}==dict(historical=4845,prior_field=4676,pre625=2752)
    assert all('637.' not in names[i] for ids in sets.values() for i in ids)
    assert set(sets['prior_field'])=={i for i in sets['historical'] if '625.full' not in names[i]}
    assert names.index('25%:zero+625.full') in sets['historical']
    assert names.index('75%:zero+old0') in sets['pre625']
    with pytest.raises(ValueError):
        sc.subsets(names,spec,former,existing+['637.full'])


def test_pooled_observations_and_all_omissions_reselect_distinct_winners():
    labels = ['zero','old','625.full','637.full','637.b']
    names,spec = build_field(labels)
    trials = []
    for z in [0.,.04]:
        y = np.array([[.15,.18],[.5,.51],[.62,np.nan]])+z
        if z:
            y[0,0] = np.nan
        p = np.broadcast_to(np.array([0.,.81,.42,.3,.5])[:,None,None],(5,3,2))
        trials.append((y,p,np.array(['1','2','X'])))
    report = sc.summarize_panel(trials,labels,labels[:2],labels[:3],(names,spec))
    assert report['seed']==637
    rows = {r['comparison']:r for r in report['comparisons']}
    assert len(rows)==len(names)-1+5
    assert rows['own_pairs']['rivals']==12 and rows['field']['rivals']==22
    assert rows['historical']['rivals']==12
    assert rows['pre625']['rivals']==rows['prior_field']['rivals']==5
    minima = []
    for omit in [None,'1','2','X']:
        curve_loss = np.mean([[np.nanmean(abs(y[c!=omit]-(w*p[i]+(1-w)*p[j])[c!=omit]))
                               for i,j,w in spec] for y,p,c in trials],0)
        allowed = [i for i,name in enumerate(names) if '637.' not in name]
        minima.append(names[allowed[curve_loss[allowed].argmin()]])
        row = rows['historical']
        actual = row['gain'] if not omit else row['omissions'][report['chromosomes'].index(omit)]
        assert actual==pytest.approx(min(curve_loss[allowed])-curve_loss[3])
    assert len(set(minima))>1 and row['winner']==minima[0]


def test_favorable_field_repeats_all_subsets_and_individual_intervals():
    labels = ['zero','old','625.full','637.full']
    y = np.ones((3,1))
    p = np.array([0.,.4,.5,.9])[:,None,None]*y
    report = sc.summarize_panel([(y,p,np.array(list('12X')))],labels,labels[:2],labels[:3],build_field(labels))
    for key in ('field','historical','prior_field','pre625','625.full','own_pairs'):
        rows = [r for r in report['comparisons'] if r['comparison']==key]
        assert [r['draws'] for r in rows]==[16384,65536]
        assert all(r['lower_97_5']>0 for r in rows)


def test_issue_guard_rejects_changed_pin_missing_method_gene_clock_zero_and_forecast(monkeypatch):
    genes = np.array(['G','H'])
    with TemporaryDirectory() as work:
        root = Path(work)
        dest = root/'issued'
        dest.mkdir()
        modes = (*sc.MODES,*sc.DIAGNOSTICS)
        for key in modes:
            np.savez(dest/(key+'.npz'),genes=genes,minutes=[0],rna=[[0.,0.]],protein=[[0.,0.]])
        doc = dict(**sc.REQUIRED,minutes=[0],modes=dict.fromkeys(modes),
                   files={k+'.npz':sc.digest(dest/(k+'.npz')) for k in modes})
        receipt = dest/'issued.json'
        def register():
            receipt.write_text(json.dumps(doc))
            monkeypatch.setattr(sc,'PIN',sc.digest(receipt))
        register()
        def load(timed=(0,),axis=genes):
            return sc.read_promoters(root,dict.fromkeys(timed,0),axis)
        assert list(load())==['637.'+m for m in sc.MODES]
        with pytest.raises(ValueError):
            load((1,))
        with pytest.raises(ValueError):
            load(axis=genes[::-1])
        receipt.write_text('{}')
        with pytest.raises(ValueError):
            load()
        doc['forecasts'] = list(sc.MODES[1:])
        register()
        with pytest.raises(ValueError):
            load()
        doc['forecasts'] = list(sc.MODES)
        register()
        np.savez(dest/'zero.npz',genes=genes,minutes=[0],rna=[[0.,1.]],protein=[[0.,0.]])
        with pytest.raises(ValueError):
            load()
        doc['files']['zero.npz'] = sc.digest(dest/'zero.npz')
        register()
        with pytest.raises(ValueError):
            load()
