"""Publish genuine Babraham native outputs from the original caller's signed input requests."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np

import repeat_turnover_multichemistry_fit as issuer
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json
from repeat_turnover_transfer37_kumo_replay import physical_call


def prepare(study,stage):
    history=study.parent/'2026-12-07-repeat-turnover-multichemistry/repro/issuing_code'
    for name in ('repeat_turnover_sparse_predict.py','repeat_kumo_regression.py','repeat_tabicl_regression.py'):
        dst=study/'repro'/name
        if not dst.exists():shutil.copyfile(history/name,dst)
        if digest(dst)!=digest(history/name):raise ValueError('Different Babraham original')
    registry=json.loads((stage/'source_packets.json').read_text())
    target=stage/'originals';target.mkdir(exist_ok=True)
    cases={}
    for label,record in registry['packets'].items():
        src=stage/'packets'/(label+'.npz');dst=target/(label+'_packet.npz')
        if not dst.exists():os.link(src,dst)
        if digest(dst)!=record['sha256']:raise ValueError('Different physical source request')
        panel=next(p for s,p in registry['panels'].items() if label.startswith(s+'_'))
        allowed=[engine for engine,calls in panel['registered_requests'].items() if label in calls]
        save_json(dst.with_suffix('.json'),dict(packet=record['sha256'],family='babraham',registration=registry['registration'],
            engines=allowed,held_protein_outcomes=0))
        cases[label]=record['sha256']
    save_json(target/'source_packets.json',dict(families={'babraham':study.name},cases=cases,original_capture=digest(stage/'source_packets.json')))


def canonical(study,stage,site,engine):
    spec=json.loads((stage/'source_packets.json').read_text())
    declared=spec['panels'][site];requests=iter(declared['registered_requests'][engine]);matched=[]
    src=study/'models'/(site+'_features.npz')
    if digest(src)!=declared['features'] or (study/'release.json').exists():raise ValueError('Different panel or reopened endpoint')
    def replay(x,y,q,task,weight):
        if task!=engine:raise ValueError('Incorrect public original')
        label=next(requests);meta=spec['packets'][label];fingerprint=physical_call(x,y,q,'')
        if meta['matrix']!=fingerprint:raise ValueError('The original caller requests different data')
        raw=stage/'originals/public'/(label+'_'+engine+'.npz');side=raw.with_suffix('.json');receipt=json.loads(side.read_text())
        if receipt['output']!=digest(raw) or receipt['packet']!=meta['sha256']:raise ValueError('Changed original predictions')
        with np.load(raw) as b,np.load(stage/'packets'/(label+'.npz')) as actual:
            np.testing.assert_equal(b['ids'],actual['ids']);np.testing.assert_equal(b['train_ids'],actual['train_ids'])
            if not np.isfinite(b['values']).all():raise ValueError('Incomplete native functional')
            matched.append(digest(side));return {k.split('/',1)[1]:b['values'][:,i] for i,k in enumerate(b['names'].tolist())}
    with tempfile.TemporaryDirectory(dir=stage) as scratch:
        work=Path(scratch);models=work/'models';models.mkdir();os.link(src,models/src.name)
        with patch.object(issuer,'public',replay):issuer.issue(work,site,engine,None)
        if next(requests,None) is not None:raise ValueError('Incomplete accepted requests')
        output=models/(site+'_'+engine+'.npz')
        with np.load(output) as b:
            if b['values'].shape!=(declared['queries'],12) or not np.isfinite(b['values']).all():raise ValueError('Incomplete predictions')
            if engine in ('tabicl','kumo_large') and (b['oof'].shape!=(declared['training'],) or not np.isfinite(b['oof']).all()):
                raise ValueError('Missing genuine fold predictions')
        dst=study/'models'/output.name
        if not dst.exists():os.link(output,dst)
        if digest(dst)!=digest(output):raise ValueError('Previously issued predictions changed')
        save_json(stage/(site+'_'+engine+'_issued.json'),dict(output=digest(dst),calls=matched,source=digest(stage/'source_packets.json')))


if __name__=='__main__':
    action=sys.argv[1];study,stage=map(Path,sys.argv[2:4])
    if action=='prepare':prepare(study,stage)
    elif action=='canonical':canonical(study,stage,*sys.argv[4:])
    else:raise ValueError(action)
