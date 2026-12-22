from copy import deepcopy

import numpy as np
import pytest

from scripts.systems_cascade_score import external_roles, reference_panel, groups, summarize_set


def test_external_inputs_are_all_and_only_the_authorized_interventions():
    r = dict(receiver='Manchester',held=['E-MTAB-9881'],sources=['GSE53405','GSE33538','GSE69822'],
             outputs={'E-MTAB-9881':'file'})
    external_roles(r)
    for k,v in [('receiver','Kiselev'),('held',['GSE33538']),('sources',['GSE33538']),
                ('sources',r['sources']+['E-MTAB-9881']),('outputs',{'other':'file'})]:
        changed = deepcopy(r)
        changed[k] = v
        with pytest.raises(ValueError):
            external_roles(changed)


def test_manufactured_target_order_and_broken_support():
    genes = np.array(['G1','G2'])
    ref = dict(genes=genes,minutes=np.array([30,90,180]),y=np.array([[1.,2.,3.],[np.nan]*3]))
    assert np.isnan(reference_panel(ref,genes,'y',1)[1]).all()
    with pytest.raises(ValueError):
        reference_panel(ref,genes[::-1],'y',1)
    with pytest.raises(ValueError):
        reference_panel(ref,genes,'y',2)
    ref['y'][1,0] = 4.
    with pytest.raises(ValueError):
        reference_panel(ref,genes,'y',1)


def test_group_sensitivities_have_separate_masks_and_no_double_weight():
    assert groups('external')['Manchester']==['y']
    assert groups('external')['Manchester_finite']==['y_finite']
    assert len(groups('external'))==6
    assert groups('original')['Weizmann']==['GSE33538','GSE53405']


def test_restricted_forecasts_drop_other_pairs_retain_nominee_pairs_and_zero():
    y = np.array([[.15,.22],[.2,.51],[.3,.1]])
    predictions = np.stack([y*.95,y*0.,y*.4,y*.65])
    trial = y,predictions,np.array(['1','2','3'])
    labels = ['external','cascade_zero','cascade','cascade_smooth']
    answer = summarize_set([trial],labels,['1','2','3'],labels[1:])
    assert answer['models']==labels[1:]
    rows = {r['comparison']:r for r in answer['comparisons']}
    assert rows['field']['winner']=='cascade_smooth'
    assert rows['field']['rivals']==5 and rows['own_pairs']['rivals']==6
    assert not any('external' in k for k in rows)
    np.testing.assert_allclose(rows['field']['loss'],np.mean(y*.6))
