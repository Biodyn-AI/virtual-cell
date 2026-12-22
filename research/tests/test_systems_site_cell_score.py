"""Synthetic state alignment and independent scoring of small experiments."""
import json
import numpy as np
import pytest

from scripts import systems_site_cell_score as sc
from vhcell.systems_field import build_field


def test_roster_and_scope():
    old = ['zero']+[f'old{i}' for i in range(71)]
    new = ['661.'+m for m in sc.MODES if m not in ('zero','half_step')]
    new += ['661.'+k for k in sc.SCALES]
    names, spec = build_field(old+new)
    assert len(names)==11310
    sets = sc.contests(names,spec,old)
    assert {k:len(v) for k,v in sets.items()}==dict(field=11051,own_pairs=258,distinct=11049,historical=7740)
    assert {names[k] for k in set(sets['field'])-set(sets['distinct'])}=={
        '50%:zero+661.double','75%:zero+661.quadruple'}
    with pytest.raises(ValueError):
        sc.contests(names,spec,old+[sc.NOMINEE])


def test_pooled_observations_and_all_omissions_reselect_distinct_winners():
    labels = ['zero','old','625.full','661.coupled','661.b']
    names,spec = build_field(labels)
    trials = []
    for z in [0.,.04]:
        y = np.array([[.15,.18],[.5,.51],[.62,np.nan]])+z
        if z:
            y[0,0] = np.nan
        p = np.broadcast_to(np.array([0.,.81,.42,.3,.5])[:,None,None],(5,3,2))
        trials.append((y,p,np.array(['1','2','X'])))
    report = sc.summarize_panel(trials,labels,labels[:3],(names,spec))
    assert report['seed']==637
    rows = {r['comparison']:r for r in report['comparisons']}
    assert len(rows)==len(names)-1+4
    assert rows['own_pairs']['rivals']==12 and rows['field']['rivals']==22
    assert rows['historical']['rivals']==12
    minima = []
    for omit in [None,'1','2','X']:
        curve_loss = np.mean([[np.nanmean(abs(y[c!=omit]-(w*p[i]+(1-w)*p[j])[c!=omit]))
                               for i,j,w in spec] for y,p,c in trials],0)
        allowed = [i for i,name in enumerate(names) if '661.' not in name]
        minima.append(names[allowed[curve_loss[allowed].argmin()]])
        row = rows['historical']
        actual = row['gain'] if not omit else row['omissions'][report['chromosomes'].index(omit)]
        assert actual==pytest.approx(min(curve_loss[allowed])-curve_loss[3])
    assert len(set(minima))>1 and row['winner']==minima[0]


def test_favorable_field_repeats_all_subsets_and_individual_intervals():
    labels = ['zero','old','625.full','661.coupled']
    y = np.ones((3,1))
    p = np.array([0.,.4,.5,.9])[:,None,None]*y
    report = sc.summarize_panel([(y,p,np.array(list('12X')))],labels,labels[:3],build_field(labels))
    for key in ('field','historical','distinct','625.full','own_pairs'):
        rows = [r for r in report['comparisons'] if r['comparison']==key]
        assert [r['draws'] for r in rows]==[16384,65536]
        assert all(r['lower_97_5']>0 for r in rows)


def test_frozen_axis_integrity_and_scaled_projections(tmp_path,monkeypatch):
    folder = tmp_path/'issued'
    folder.mkdir()
    genes = np.array(['G','H'])
    rows = np.array([[0.,0.],[.001,.3]])
    for name in sc.MODES:
        signal = rows*float(name!='zero')
        np.savez(folder/(name+'.npz'),genes=genes,minutes=[0,5],rna=signal,protein=-signal)
    record = dict(**sc.REQUIRED,minutes=[0,5],modes=dict.fromkeys(sc.MODES),
                  files={f.name:sc.digest(f) for f in folder.glob('*.npz')})
    receipt = folder/'issued.json'
    def register():
        receipt.write_text(json.dumps(record))
        monkeypatch.setattr(sc,'PIN',sc.digest(receipt))
    register()
    def read(axis=genes,t=5):
        return sc.cell(tmp_path,{0:0,t:1},axis)
    bank = read()
    assert len(bank)==15 and list(bank)[0]==sc.NOMINEE
    assert '661.zero' not in bank and '661.half_step' not in bank
    for name,scale in sc.SCALES.items():
        np.testing.assert_array_equal(bank['661.'+name]['protein'],-rows*scale)
    with pytest.raises(ValueError):
        read(genes[::-1])
    with pytest.raises(ValueError):
        read(t=7)
    f = folder/'zero.npz'
    np.savez(f,genes=genes,minutes=[0,5],rna=rows,protein=rows)
    with pytest.raises(ValueError):
        read()
    record['files'][f.name] = sc.digest(f)
    register()
    with pytest.raises(ValueError):
        read()
    record['inputs'] = {}
    register()
    with pytest.raises(ValueError):
        read()
