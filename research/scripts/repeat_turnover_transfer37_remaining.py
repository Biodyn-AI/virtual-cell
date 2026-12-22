"""Reproduce the original public regressors on every remaining registered protein and peptide arm."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_transfer37_kumo_replay import physical_call
from repeat_turnover_transfer37_tabdpt_original import compare
from repeat_turnover_transfer37_tabdpt_packets import load_issuer


def read(path):
    return json.loads(path.read_text())


def historical_columns(names,values,budget,rows):
    prefix='full/direct/' if budget=='lower' else 'direct/'
    return values[:rows,[names.index(prefix+k) for k in ('mean','median')]]


def prepare(study,stage):
    master=stage.parent/'f37_all_original_contracts'
    data=read(master/'source_contracts.json')
    if data['receiving_query_outcomes_read'] or data['numerical_predictions_created']:
        raise ValueError('Different source capture')
    source=study/'repro/repeat_turnover_multichemistry_fit.py'
    info=dict(issuer=digest(source),public=data['public'],sites={},native_sources=digest(master/'source_contracts.json'))
    for region,r in data['populations'].items():
        site,budget=region.split('/')
        key=site+'_'+budget
        contracts=[]
        for design in r['engines']['tabdpt']:
            tag=design['tag'];stem=design['stem']
            contracts.append(dict(tag=tag,sha256=data['packets'][stem]['sha256']))
        info['sites'][key]=dict(contracts=contracts)
        for engine in r['engines']:
            for design in r['engines'][engine]:
                tag,stem=design['tag'],design['stem']
                packet=master/'packets'/(stem+'.npz');dest=stage/(stem+'_packet.npz')
                expected=data['packets'][stem]['sha256']
                if digest(packet)!=expected:raise ValueError('Changed native design')
                if not dest.exists():os.link(packet,dest)
                if digest(dest)!=expected:raise ValueError('Different materialized request')
                save_json(dest.with_suffix('.json'),dict(packet=expected,held_query_labels=0,query_p21_read=0))
    save_json(stage/'source_packets.json',info)
    for budget in ('lower','peptide'):
        p=stage/('cambridge_'+budget+'_full_direct_packet.npz')
        out=stage/('cambridge_'+budget+'_reference_packet.npz')
        with np.load(p) as q:
            save_npz(out,{'ids':q['ids'][:192],'q':q['q'][:192],**{k:q[k] for k in ('train_ids','x','y')}})
        save_json(out.with_suffix('.json'),dict(packet=digest(out),full=digest(p),query_p21_read=0,held_query_labels=0))


def bank_path(stage,stem,engine):
    if engine=='tabdpt':
        return stage/(stem+'_forecast.npz')
    return stage/'public'/(stem+'_'+engine+'.npz')


def check_calibration(train_ids,observed,pieces):
    by_protein={}
    for ids,values in pieces:
        for protein,value in zip(ids,np.clip(values,0,1),strict=True):
            if protein in by_protein:raise ValueError('Overlapping calibration folds')
            by_protein[protein]=value
    if set(train_ids)!=set(by_protein):raise ValueError('Different calibration protein roster')
    np.testing.assert_array_equal(observed,[by_protein[k] for k in train_ids])


def parity(study,stage,budget,engine):
    n=192 if engine=='tabicl' else 256
    stem='cambridge_'+budget+('_reference' if engine=='tabicl' else '_full_direct_pilot_256')
    bank=bank_path(stage,stem,engine);side=read(bank.with_suffix('.json'))
    prior=(study if budget=='lower' else study/'peptide')/'models'/('cambridge_'+engine+'.npz')
    if digest(bank)!=side['output']:raise ValueError('Different original-bank output')
    with np.load(prior) as original,np.load(bank) as p:
        np.testing.assert_equal(original['ids'][:n],p['ids'])
        if budget=='peptide':np.testing.assert_equal(original['anchors'],p['train_ids'])
        else:np.testing.assert_equal(original['train_ids'],p['train_ids'])
        historical=historical_columns(original['names'].tolist(),original['values'],budget,n)
        labels=[s.split('/')[-1] for s in p['names']]
        measured=p['values'][:,[labels.index(k) for k in ('mean','median')]]
        errors=compare(np.clip(measured,0,1),historical)
    if not errors['passed']:raise ValueError(('Real Cambridge reference did not reproduce',budget,engine,errors))
    receipt=dict(engine=engine,budget=budget,original=digest(prior),measured=digest(bank),support=errors)
    save_json(stage/(engine+'_'+budget+'_accepted.json'),receipt)


def canonical(study,stage,site,budget,engine):
    master=stage.parent/'f37_all_original_contracts'
    document=read(master/'source_contracts.json')
    source=read(stage/'source_packets.json')
    if source['native_sources']!=digest(master/'source_contracts.json'):
        raise ValueError('Different original request roster')
    fit,lower_source=load_issuer(study);helper=sys.modules[fit.public.__module__]
    if digest(Path(helper.__file__))!=source['public']:raise ValueError('Different original public model')
    if not read(stage/(engine+'_'+budget+'_accepted.json'))['support']['passed']:
        raise ValueError('Missing actual budget-specific historical parity')
    prior=study/'repro/repeat_peptide_turnover_transfer_fit.py'
    spec=importlib.util.spec_from_file_location('external_peptide_canonical',prior)
    peptide=importlib.util.module_from_spec(spec);spec.loader.exec_module(peptide)
    original=fit if budget=='lower' else peptide
    region=document['populations'][site+'/'+budget];designs=region['engines'][engine];calls=[];folds=[]
    def replay(x,y,q,task,weight):
        design=designs[len(calls)]
        tag=design['stem'];packet=stage/(tag+'_packet.npz')
        path=bank_path(stage,tag,engine);receipt=read(path.with_suffix('.json'))
        if (physical_call(x,y,q,engine)!=design['engine_call'] or task!=engine or digest(path)!=receipt['output']
                or digest(packet)!=document['packets'][tag]['sha256'] or receipt.get('packet',receipt.get('input'))!=digest(packet)):
            raise ValueError('Invalid original return at '+tag)
        with np.load(packet) as p,np.load(path) as bank:
            for k,real in [('x',x),('y',y),('q',q)]:np.testing.assert_equal(p[k],real)
            for k in ['ids','train_ids']:np.testing.assert_equal(p[k],bank[k])
            names=[k.split('/')[-1] for k in bank['names']]
            expected={'median','quantile_average' if engine.startswith('kumo_') else 'mean'}
            if set(names)!=expected or bank['values'].shape!=(len(q),2) or not np.isfinite(bank['values']).all():
                raise ValueError('Incomplete original functionals')
            predicted=dict(zip(names,bank['values'].T,strict=True))
            if engine=='kumo_large' and design['tag'].startswith('calibration_fold_'):
                folds.append((bank['ids'],predicted['median']))
        calls.append(dict(stem=tag,output=digest(path),receipt=digest(path.with_suffix('.json'))))
        return predicted
    base=(study if budget=='lower' else study/'peptide')/'models'
    features=base/(site+('_features.npz' if budget=='lower' else '_peptides.npz'))
    if digest(features)!=region['registered_source']:raise ValueError('Changed physical arm')
    with tempfile.TemporaryDirectory(dir=stage) as scratch:
        tmp=Path(scratch);work=tmp/'models';work.mkdir();os.link(features,work/features.name)
        if budget=='peptide':os.link(features.with_suffix('.json'),work/features.with_suffix('.json').name)
        with patch.object(fit if budget=='lower' else helper,'public',replay):
            execution='original Kumo regressor on verified bounded Metal' if engine.startswith('kumo_') else 'original CPU regressor, source-verified request replay'
            kwargs={} if budget=='lower' else dict(source_root=study,host=execution)
            original.issue(tmp,site,engine,None,**kwargs)
        out=work/(site+'_'+engine+'.npz')
        with np.load(out) as bank:
            rows=region['receiving_genes']
            if bank['values'].shape!=(rows,12 if budget=='lower' else 4) or not np.isfinite(bank['values']).all() or len(calls)!=len(designs):
                raise ValueError('Incomplete genuine canonical field')
            if budget=='lower' and engine in ('tabicl','kumo_large'):
                if bank['oof'].shape!=(region['training_genes'],) or not np.isfinite(bank['oof']).all():
                    raise ValueError('Incomplete true calibration folds')
                if engine=='kumo_large':check_calibration(bank['train_ids'],bank['oof'],folds)
        for part in ([out,out.with_suffix('.json')] if budget=='peptide' else [out]):
            dest=base/part.name
            if dest.exists():
                if digest(part)!=digest(dest):raise ValueError('Conflicting official canonical bytes')
            else:os.link(part,dest)
    save_json(stage/('sealed_'+site+'_'+budget+'_'+engine+'.json'),dict(canonical=digest(base/out.name),calls=calls,
              original_issuer=digest(lower_source if budget=='lower' else prior),budget=budget,site=site,engine=engine,held_query_labels=0))


if __name__=='__main__':
    args=sys.argv[1:];study,stage=map(Path,args[1:3])
    if args[0]=='prepare':prepare(study,stage)
    elif args[0]=='parity':parity(study,stage,*args[3:])
    elif args[0]=='canonical':canonical(study,stage,*args[3:])
    else:raise ValueError(args[0])
