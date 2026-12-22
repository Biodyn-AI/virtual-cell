"""Use the genuine frozen TabICL regressor for each Nagoya design and calibration fold."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_transfer37_tabdpt_packets import load_issuer
from repeat_turnover_transfer37_kumo_replay import physical_call


def prepare(study,stage):
    prior=stage.parent/'f37_nagoya_tabdpt';folds=stage/'fold_inputs'
    receipt=json.loads((folds/'contracts.json').read_text())
    if receipt['engine']!='tabicl' or receipt['held_query_labels'] or len(receipt['contracts'])!=9:raise ValueError('Wrong original source roster')
    for r in receipt['contracts']:
        origin=folds/(r['tag']+'.npz');dest=stage/(r['tag']+'_packet.npz')
        if digest(origin)!=r['packet']:raise ValueError(r['tag'])
        if not dest.exists():os.link(origin,dest)
        if digest(dest)!=r['packet']:raise ValueError(dest)
        save_json(dest.with_suffix('.json'),dict(packet=digest(dest),query_p21_read=0,held_protein_outcomes=0,original_call=r['call']))
    # Cambridge direct is identical across engines at the frozen issuer boundary. Capture the TabICL call independently.
    original=prior/'cambridge_full_direct_packet.npz';previous=json.loads((prior/'source_packets.json').read_text())
    if digest(original)!=previous['sites']['cambridge']['contracts'][0]['sha256']:raise ValueError('Changed Cambridge reference input')
    issuer,_=load_issuer(study)
    class Captured(Exception):pass
    with np.load(original) as b:
        def verify(x,y,q,task,weights):
            if task!='tabicl':raise ValueError('Wrong comparator')
            for name,rows in [('x',x),('y',y),('q',q)]:np.testing.assert_equal(b[name],rows)
            raise Captured
        try:
            with patch.object(issuer,'public',verify):issuer.issue(study,'cambridge','tabicl',None)
        except Captured:pass
        else:raise ValueError('Missing Cambridge native call')
        path=stage/'cambridge_reference_packet.npz'
        save_npz(path,dict(ids=b['ids'][:192],train_ids=b['train_ids'],x=b['x'],y=b['y'],q=b['q'][:192]))
    save_json(path.with_suffix('.json'),dict(packet=digest(path),native_packet=digest(original),held_protein_outcomes=0))


def parity(study,stage):
    historical=study/'models/cambridge_tabicl.npz';actual=stage/'public/cambridge_reference_tabicl.npz'
    side=json.loads(actual.with_suffix('.json').read_text())
    if side['output']!=digest(actual) or side['packet']!=digest(stage/'cambridge_reference_packet.npz'):raise ValueError('Invalid original reference')
    with np.load(historical) as old,np.load(actual) as b:
        np.testing.assert_equal(old['ids'][:192],b['ids']);np.testing.assert_equal(old['train_ids'],b['train_ids'])
        delta={}
        for label in ('median','mean'):
            a=old['values'][:192,old['names'].tolist().index('full/direct/'+label)]
            current=np.clip(b['values'][:,b['names'].tolist().index('tabicl/'+label)],0,1)
            diff=np.abs(a-current);delta[label]=dict(maximum=float(diff.max()),mean=float(diff.mean()))
            if diff.max()>2e-5 or diff.mean()>2e-6:raise ValueError(('Original Cambridge reference failed',delta))
    save_json(stage/'cambridge_accepted.json',dict(original=digest(historical),replay=digest(actual),real_rows=192,errors=delta))


def canonical(study,stage):
    issuer,origin=load_issuer(study);folds=stage/'fold_inputs';roster=json.loads((folds/'contracts.json').read_text())['contracts'];calls=[]
    def replay(x,y,q,engine,weights):
        record=roster[len(calls)];tag=record['tag'];packet=stage/(tag+'_packet.npz');fp=stage/'public'/(tag+'_tabicl.npz');note=json.loads(fp.with_suffix('.json').read_text())
        if engine!='tabicl' or physical_call(x,y,q,engine)!=record['call'] or digest(packet)!=record['packet'] or digest(fp)!=note['output'] or note['packet']!=record['packet']:raise ValueError(tag)
        with np.load(fp) as b,np.load(packet) as p:
            np.testing.assert_equal(b['ids'],p['ids']);np.testing.assert_equal(b['train_ids'],p['train_ids'])
            if len(q)!=len(b['ids']) or b['values'].shape!=(len(q),2) or not np.isfinite(b['values']).all():raise ValueError(tag)
            calls.append(tag);return {k.split('/')[1]:v for k,v in zip(b['names'],b['values'].T,strict=True)}
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        work=Path(tmp);(work/'models').mkdir();src=study/'models/nagoya_features.npz';os.link(src,work/'models'/src.name)
        with patch.object(issuer,'public',replay):issuer.issue(work,'nagoya','tabicl',None)
        fp=work/'models/nagoya_tabicl.npz';out=study/'models'/fp.name
        with np.load(fp) as b:
            if len(calls)!=9 or b['values'].shape!=(3757,12) or b['oof'].shape!=(1310,) or not np.isfinite(b['oof']).all():raise ValueError('Incomplete nine-design release')
            if out.exists():
                with np.load(out) as previous:
                    for k in b.files:np.testing.assert_equal(b[k],previous[k])
            else:os.link(fp,out)
    save_json(stage/'complete.json',dict(output=digest(out),input=digest(folds/'contracts.json'),original=digest(origin),
             reference=digest(stage/'cambridge_accepted.json'),calls=calls,receiving_rows=3757,calibration_fold_rows=1310))


if __name__=='__main__':
    {'prepare':prepare,'parity':parity,'canonical':canonical}[sys.argv[1]](Path(sys.argv[2]),Path(sys.argv[3]))
