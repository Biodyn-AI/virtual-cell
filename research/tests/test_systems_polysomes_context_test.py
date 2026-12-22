from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import systems_polysomes_context_test as study
from scripts.systems_polysomes_staging import centered_change
from vhcell.systems_polysomes_context import split_axis


def assay():
    rng=np.random.default_rng(71)
    n=48
    return dict(site=np.array('Trento'),genes=np.arange(n).astype(str),common=np.ones(n,bool),
                chromosome=(np.arange(n)%12).astype(str),levels=rng.normal(size=(n,4,2,2)))


def test_targets_and_independent_replicate():
    packet=assay()
    folds=split_axis(packet['chromosome'])
    target,held=study.truth(packet,'common','training')
    for j in range(4):
        rows=folds==j
        z=packet['levels']
        expected=centered_change(z,~rows)['y']
        np.testing.assert_array_equal(target[rows],expected[rows])
        means=z[rows]-np.median(z[~rows],axis=0)
        diff=means[:,:,1]-means[:,:,0]
        np.testing.assert_allclose(held[rows],diff[:,:,1]-diff[:,:,0])
    before=packet['levels'].copy()
    packet['levels'][folds==0,2]+=1.e5
    revised,_=study.truth(packet,'common','training')
    np.testing.assert_array_equal(target[folds==0,2],revised[folds==0,2])
    packet['levels']=before
    platform,_=study.truth(packet,'common','platform')
    np.testing.assert_array_equal(platform,centered_change(before,folds!=0,center='platform')['y'])


def test_reference_does_not_compete():
    packet=assay()
    target,held=study.truth(packet,'common','training')
    tested=study.reference(target,held,packet['chromosome'],[16384])[0]
    assert tested['loss']==pytest.approx(np.abs(target-held).mean())
    assert tested['rival_loss']==pytest.approx(np.abs(target).mean())
    assert len(tested['omissions'])==12


def test_decision_is_conjunctive():
    row=dict(gain=.02,lower_97_5=.01,omissions=[.01,.012],draws=16384)
    pairs={k:[dict(row),dict(row,draws=65536)] for k in ('Trento','Brown')}
    assert study.gate(pairs)
    pairs['Brown'][1]['lower_97_5']=0.
    assert not study.gate(pairs)
    pairs['Brown'][1]['lower_97_5']=.001
    pairs['Trento'][0]['omissions'][1]=-.01
    assert not study.gate(pairs)
    with pytest.raises(ValueError):
        study.gate({'Brown':pairs['Brown']})


def test_exact_methods_and_eligibility():
    names=study.ordered_names(['688.'+str(i) for i in range(91)]+['704.recruitment']+
                              ['704.'+str(i) for i in range(23)])
    assert len(names)==len(set(names))==146
    assert names.index('integrated')==115
    assert '696.joint' in names and 'assay_only' in names
    with pytest.raises(ValueError):
        study.ordered_names(names[:114])


def test_reject_mutated_prediction_file(tmp_path):
    p=tmp_path/'issued.json'
    (tmp_path/'forecasts.npz').write_bytes(b'changed')
    p.write_text(json.dumps(dict(files={'forecasts.npz':sha256(b'earlier').hexdigest()})))
    with pytest.raises(ValueError):
        study.verified(p,sha256(p.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        study.verified(p,'0'*64)


def test_require_both_sites_sealed_before_scoring(tmp_path):
    with pytest.raises(ValueError):
        study.complete(tmp_path,{})
    assert len(study.settings())==8
    for site,panel,center in study.settings():
        assert panel in (site.lower(),'common')
        assert center in ('training','platform')

def test_synthetic_eight_panels_have_unchanged_method_sets(tmp_path):
    methods=study.ordered_names(['688.'+str(i) for i in range(91)]+['704.recruitment']+
                               ['704.'+str(i) for i in range(23)])
    packet=assay()
    packet['trento']=packet['common']
    priors=dict(packet,external={k:np.zeros(48) for k in methods[:115]})
    dest=tmp_path/'Trento_common_training'
    dest.mkdir()
    study.model.save(dest/'forecasts.npz',priors,'common',{k:np.ones((48,4)) for k in methods[115:]},4)
    header=dict(study=706,site='Trento',panel='common',center='training',
                methods=methods,groups=study.study.groups_for(methods),genes=48,rotations=4,
                plan=study.study.PLAN,files={'forecasts.npz':study.digest(dest/'forecasts.npz')})
    receipt=study.write(dest/'issued.json',header)
    forecast=study.recover(dest,receipt,packet,methods)
    assert forecast.shape==(146,48,4)
    with pytest.raises(ValueError):
        study.recover(dest,receipt,packet,methods[::-1])


def test_summary_does_not_replace_primary_by_supportive_sensitivity():
    panels={}
    for key in study.settings():
        by_method={}
        for model in study.FOCAL:
            names=['field']+list(study.ABLATIONS) if model=='integrated' else ['field']
            by_method[model]={n:[dict(gain=.02,lower_97_5=.01,omissions=[.01,.012],draws=16384)] for n in names}
        panels[study.tag(key)]=dict(comparisons=by_method)
    assert study.decisions(panels)['primary']
    panels['Trento_common_training']['comparisons']['integrated']['field'][0]['lower_97_5']=-.001
    out=study.decisions(panels)
    assert not out['primary']
    assert out['external'] and out['earlier'] and out['contributions']['no_estradiol']


def test_untrusted_files_and_missing_release_refused(tmp_path):
    (tmp_path/'input').write_text('one')
    study.check_files(tmp_path,{'input':study.digest(tmp_path/'input')})
    with pytest.raises(ValueError):
        study.check_files(tmp_path,{'../outside':'0'*64})
    with pytest.raises(ValueError):
        study.check_files(tmp_path,{'input':'0'*64})
