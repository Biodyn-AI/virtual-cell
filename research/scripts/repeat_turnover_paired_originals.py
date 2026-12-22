"""Recover the actual study-specific regressors for F40, F45 and F48 paired fields."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from repeat_peptide_turnover_transfer_fit import PUBLIC
import repeat_turnover_sparse_predict as original
from repeat_turnover_change_sources import capture_calls
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

STUDIES={'40':'2026-12-07-repeat-turnover-local-peptides','45':'2026-12-07-repeat-turnover-perturbation',
         '48':'2026-12-07-repeat-turnover-perturbation-external'}


def paired_ids(ids,role,late):
    if late.shape!=(len(ids),2) or np.isfinite(late[~role]).any():raise ValueError('Masked arm or pairing differs')
    return ids[role&np.isfinite(late).all(axis=1)],ids[~role]


def original_call(root,family,site,task,callback):
    path=root/'repro'/('repeat_turnover_local_peptide_fit.py' if family=='40' else 'repeat_turnover_perturbation.py')
    spec=importlib.util.spec_from_file_location('frozen_paired_issuer',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if digest(Path(original.__file__))!=digest(root/'repro/repeat_turnover_sparse_predict.py'):raise ValueError('Changed public regressor')
    # F40 binds public once at import. F45 and F48 import it inside issue().
    with patch.object(module if family=='40' else original,'public',callback):
        if family=='40':module.issue(root,site,task,None,'local')
        elif family=='45':module.issue(root,site,task,None)
        elif family=='48':module.issue(root,site,task,None,source_root=root)
        else:raise ValueError(family)


def identifiers(root,family,site):
    if family=='40':
        with np.load(root/'models'/(site+'_shared.npz')) as b:train,held=b['anchors'],b['ids']
        with np.load(root.parent/'2026-12-07-repeat-turnover-cambridge-nagoya'/(site+'_local.npz')) as b:
            if np.isfinite(b['late_cal'][~b['anchor']]).any():raise ValueError('Masked absolute endpoint differs')
            np.testing.assert_equal(held,b['ids'][~b['anchor']])
    else:
        with np.load(root/(site+'_features.npz')) as b:train,held=paired_ids(b['ids'],b['role'],b['late'])
    with np.load(root/'models'/(site+'_classical.npz')) as b:
        np.testing.assert_equal(train,b['anchors']);np.testing.assert_equal(held,b['ids'])
    return train,held


def prepare(studies,stage):
    cases={};existing={};needed={}
    for family,folder in STUDIES.items():
        root=studies/folder
        for site in (('swiss','dundee') if family=='48' else ('cambridge','nagoya')):
            train,held=identifiers(root,family,site)
            prior={};missing=[];canonical=None
            for engine in PUBLIC:
                parts=capture_calls(lambda cb:original_call(root,family,site,engine,cb),engine)
                if canonical is None:canonical=parts
                else:
                    for current,first in zip(parts,canonical,strict=True):
                        for a,b in zip(current,first,strict=True):np.testing.assert_equal(a,b)
                out=root/'models'/(site+'_'+engine+'.npz')
                if out.is_file():
                    with np.load(out) as b:
                        np.testing.assert_equal(b['ids'],held);np.testing.assert_equal(b['anchors'],train)
                        if b['values'].shape!=(len(held),4):raise ValueError(engine)
                    prior[engine]=digest(out)
                else:missing.append(engine)
            if set(prior)|set(missing)!=set(PUBLIC):raise ValueError(site)
            existing[family+'_'+site]=prior;needed[family+'_'+site]=missing
            for mode,(x,y,q) in zip(('direct','residual'),canonical,strict=True):
                tag=f'f{family}_{site}_{mode}';p=stage/(tag+'_packet.npz')
                if x.shape[0]!=len(train) or len(q)!=len(held):raise ValueError('Receiver dimensions changed')
                save_npz(p,dict(x=x,y=y,q=q,ids=held,train_ids=train))
                save_json(p.with_suffix('.json'),dict(packet=digest(p),registration=digest(root/'registered_plan.md'),
                          held_protein_outcomes=0,family=family,site=site,engines=list(PUBLIC),design=list(x.shape),queries=len(held)))
                cases[tag]=digest(p)
    save_json(stage/'source_packets.json',dict(cases=cases,families=STUDIES,engines=list(PUBLIC),earlier=existing,missing=needed))


def canonical(studies,stage,family,site,engine):
    root=studies/STUDIES[family];train,held=identifiers(root,family,site);rows=[]
    def replay(x,y,q,task,weight):
        tag=f'f{family}_{site}_'+('direct','residual')[len(rows)]
        p=stage/(tag+'_packet.npz');out=stage/'public'/(tag+'_'+engine+'.npz')
        rec=json.loads(out.with_suffix('.json').read_text())
        if engine!=task or digest(p)!=rec['packet'] or digest(out)!=rec['output']:raise ValueError(tag)
        with np.load(p) as b,np.load(out) as pred:
            for k,v in [('x',x),('y',y),('q',q)]:np.testing.assert_equal(b[k],v)
            np.testing.assert_equal(held,pred['ids']);np.testing.assert_equal(train,pred['train_ids'])
            names=pred['names'];values=pred['values']
        rows.append(rec);return {k.split('/')[-1]:v for k,v in zip(names,values.T,strict=True)}
    original_call(root,family,site,engine,replay)
    if len(rows)!=2:raise ValueError('Source issuer did not consume both inputs')
    path=root/'models'/(site+'_'+engine+'.npz')
    save_json(stage/(f'f{family}_{site}_{engine}_issued.json'),dict(output=digest(path),public=rows,training=len(train),queries=len(held)))


if __name__=='__main__':
    mode,studies,stage=sys.argv[1:4];studies=Path(studies);stage=Path(stage)
    if mode=='prepare':prepare(studies,stage)
    elif mode=='canonical':canonical(studies,stage,*sys.argv[4:])
    else:raise ValueError(mode)
