"""Recover the exact independent F52/F55 public-method inputs through the originally frozen issuers."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from repeat_peptide_turnover_transfer_fit import PUBLIC
import repeat_turnover_landmark_predict as landmark
import repeat_turnover_perturbation as abundance
import repeat_turnover_sparse_predict as original
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

STUDIES={'52':'2026-12-07-repeat-turnover-abundance-external','55':'2026-12-07-repeat-turnover-landmark-external'}


def capture_calls(issuer,engine):
    calls=[]
    class Prepared(Exception):pass
    def capture(x,y,q,task,weight):
        if engine!=task or x.shape[0]!=len(y) or q.shape[1]!=x.shape[1] or not np.isfinite(np.r_[x.ravel(),y,q.ravel()]).all():
            raise ValueError('Different source or calibration/receiving design')
        calls.append((x.copy(),y.copy(),q.copy()))
        if len(calls)==2:raise Prepared
        # The direct output is never written. Only its dictionary keys are read before
        # the independent residual input is passed to the second call.
        return {k:np.zeros(len(q)) for k in ('median','quantile_average' if engine.startswith('kumo') else 'mean')}
    try:issuer(capture)
    except Prepared:return calls
    raise ValueError('Expected two registered direct and residual calls')


def invoke(root,family,site,task,callback):
    module=abundance if family=='52' else landmark
    for m in (module,original):
        src=Path(m.__file__)
        if digest(src)!=digest(root/'repro'/src.name):raise ValueError('Historical initializer source differs')
    with patch.object(original,'public',callback):
        if family=='52':
            abundance.issue(root,site,task,None,source_root=root.parent/'2026-12-07-repeat-turnover-perturbation-external')
        else:landmark.issue(root,site,task,'recovered genuine original',None)


def cohort(root,family,site):
    if family=='52':
        with np.load(root/(site+'_features.npz')) as b:
            ids,role,late=b['ids'],b['role'],b['late']
        if np.isfinite(late[~role]).any():raise ValueError('Unmasked abundance target')
        fit=role&np.isfinite(late).all(axis=1);held=~role
    else:
        with np.load(root/(site+'_early.npz')) as b,np.load(root/(site+'_local.npz')) as c:
            ids=b['ids'];_,_,fit,held=landmark.assay_inputs(b,c)
    panel=root/'models'/(site+'_classical.npz')
    with np.load(panel) as bank:
        np.testing.assert_equal(bank['ids'],ids[held]);np.testing.assert_equal(bank['anchors'],ids[fit])
    return ids[fit],ids[held]


def prepare(studies,stage):
    cases={};stage.mkdir(exist_ok=True,parents=True)
    for family,folder in STUDIES.items():
        root=studies/folder
        for site in ('dundee','swiss' if family=='52' else 'zurich'):
            train,held=cohort(root,family,site);reg=digest(root/'registered_plan.md')
            tags=[f'f{family}_{site}_{mode}' for mode in ('direct','residual')]
            canonical=None
            for engine in PUBLIC:
                def run(cb):
                    invoke(root,family,site,engine,cb)
                arrays=capture_calls(run,engine)
                if canonical is not None:
                    for current,original_ in zip(arrays,canonical,strict=True):
                        for actual,previous in zip(current,original_,strict=True):np.testing.assert_equal(actual,previous)
                else:canonical=arrays
            for label,(x,y,q) in zip(tags,canonical,strict=True):
                if len(train)!=len(y) or len(held)!=len(q):raise ValueError('Different frozen gene support')
                target=stage/(label+'_packet.npz')
                save_npz(target,dict(x=x,y=y,q=q,ids=held,train_ids=train))
                save_json(target.with_suffix('.json'),dict(packet=digest(target),registration=reg,held_protein_outcomes=0,
                          family=family,site=site,engines=list(PUBLIC),design=list(x.shape),queries=len(held)))
                cases[label]=digest(target)
    save_json(stage/'source_packets.json',dict(cases=cases,families=STUDIES,engines=list(PUBLIC),required_real_calls=40))


def canonical(studies,stage,family,site,engine):
    root=studies/STUDIES[family];train,held=cohort(root,family,site);receipts=[]
    tags=[f'f{family}_{site}_{mode}' for mode in ('direct','residual')]
    def replay(x,y,q,task,weights):
        label=tags[len(receipts)];p=stage/(label+'_packet.npz');case=stage/'public'/(label+'_'+engine+'.npz')
        meta=json.loads(case.with_suffix('.json').read_text())
        if engine!=task or meta['packet']!=digest(p) or meta['output']!=digest(case):raise ValueError(label)
        with np.load(p) as context,np.load(case) as out:
            for k,actual in [('x',x),('y',y),('q',q)]:np.testing.assert_equal(context[k],actual)
            np.testing.assert_equal(train,out['train_ids']);np.testing.assert_equal(held,out['ids'])
            labels=out['names'].tolist();values=out['values']
            if values.shape!=(len(q),2) or not np.isfinite(values).all():raise ValueError('Incomplete real outputs')
        receipts.append(meta)
        return {name.split('/')[-1]:values[:,j] for j,name in enumerate(labels)}
    invoke(root,family,site,engine,replay)
    if len(receipts)!=2:raise ValueError('Missing canonical model input')
    path=root/'models'/(site+'_'+engine+'.npz')
    save_json(stage/(f'f{family}_{site}_{engine}_issued.json'),dict(output=digest(path),public=receipts,
              training=len(train),queries=len(held),registration=digest(root/'registered_plan.md')))


if __name__=='__main__':
    mode,studies,stage=sys.argv[1:4];studies=Path(studies);stage=Path(stage)
    if mode=='prepare':prepare(studies,stage)
    elif mode=='canonical':canonical(studies,stage,*sys.argv[4:])
    else:raise ValueError(mode)
