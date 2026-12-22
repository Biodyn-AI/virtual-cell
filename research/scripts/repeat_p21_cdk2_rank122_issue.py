"""Prepare identical protein-imputation packets, issue conventional predictors and merge originals."""
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np

from repeat_p21_cdk2_rank122_model import percentile
from repeat_p21_cdk2_rank122_sources import FIELDS
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


ENGINES=('kumo_medium','tabicl')


def prepare(folder):
    sources=json.loads((folder/'roster.json').read_text())
    calibration=json.loads((folder/'calibration.json').read_text())
    curves=folder.parent/'cross_sectional_87/native.npz'
    if digest(curves)!='d242c0f41d606b6cca47d850ed8eaf09a8dd557fb20e6a65636ea65bdd7a53c3':
        raise ValueError('Different native Barr–Heldt source')
    with np.load(curves) as v:states=dict(v)
    for site,field in FIELDS:
        group=site+'_'+field;rp=folder/'roster'/(group+'.npz');cp=folder/'calibration'/(group+'.npz')
        if digest(rp)!=sources['groups'][group]['sha256'] or digest(cp)!=calibration['groups'][group]['output']:
            raise ValueError('Source packet or calibration changed')
        with np.load(rp) as r,np.load(cp) as c:
            ids=r['ids'];fold=r['fold'];x=r['x'];y=c['y'];train=fold>=0;query=~train
            np.testing.assert_equal(ids[train],c['ids'])
            if not np.isfinite(y).all():raise ValueError('Missing predeclared calibration requires explicit accounting')
            features=percentile(x)
            p=folder/'packets'/(group+'.npz')
            save_npz(p,dict(ids=ids[query],train_ids=ids[train],x=features[train],y=percentile(y),q=features[query],
                            features=x,fold=fold,calibration=y,**states))
        save_json(p.with_suffix('.json'),dict(packet=digest(p),roster=digest(rp),calibration=digest(cp),
            native=digest(curves),engines=list(ENGINES),held_values_decoded=0))


def conventional(folder):
    import repeat_p21_cdk2_rank122_model as model
    import repeat_p21_phase_occupancy as phase
    from repeat_p21_adaptive_rank import convex_weights
    program=inspect.getsource(model)
    program=program.replace('from repeat_p21_adaptive_rank import convex_weights','from scipy.optimize import minimize\n'+inspect.getsource(convex_weights))
    program=program.replace('from repeat_p21_phase_occupancy import intervals, observation as rank_likelihood',
              'from scipy.special import ndtr\n'+inspect.getsource(phase.intervals)+'\n'+inspect.getsource(phase.observation).replace('def observation(','def rank_likelihood('))
    program+="""
import io,sys,json
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    methods,weight=forecasts(b['features'],b['fold'],b['calibration'],{n:b[n] for n in ('intact','clearance_disabled','p53_disabled')})
    names=sorted(methods)
    buf=io.BytesIO()
    np.savez_compressed(buf,names=np.array(names),values=np.column_stack([methods[n] for n in names]),weights=np.array(json.dumps(weight)),ids=b['ids'])
sys.stdout.buffer.write(buf.getvalue())
"""
    adapter=folder.parents[2]/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    for site,field in FIELDS:
        group=site+'_'+field;p=folder/'packets'/(group+'.npz');dest=folder/'conventional'/p.name
        if dest.with_suffix('.json').is_file():continue
        answer=remote(adapter,program,'issue',p.read_bytes())
        with np.load(io.BytesIO(answer)) as b,np.load(p) as original:
            np.testing.assert_equal(b['ids'],original['ids'])
            if len(set(b['names']))!=len(b['names']) or not np.isfinite(b['values']).all():raise ValueError('Invalid native reports')
            save_npz(dest,dict(b))
        save_json(dest.with_suffix('.json'),dict(output=digest(dest),packet=digest(p),implementation=sha256(program.encode()).hexdigest()))
        print(group,flush=True)


def collect(folder):
    registry={}
    for site,field in FIELDS:
        group=site+'_'+field
        p=folder/'packets'/(group+'.npz')
        with np.load(p) as packet:ids=packet['ids'];train=packet['train_ids']
        names=[];values=[];sources={}
        for label,bank in [('conventional',folder/'conventional'/(group+'.npz')),
                           *[(e,folder/'public'/(group+'_'+e+'.npz')) for e in ENGINES]]:
            meta=json.loads(bank.with_suffix('.json').read_text())
            if meta['packet']!=digest(p) or meta['output']!=digest(bank):raise ValueError('Changed issued predictions')
            sources[label]=digest(bank.with_suffix('.json'))
            with np.load(bank) as a:
                np.testing.assert_array_equal(a['ids'],ids)
                if label!='conventional':
                    np.testing.assert_equal(a['train_ids'],train)
                    if meta['independent_repeat']!=digest(bank):raise ValueError('Original repeat missing')
                names.extend(a['names'].tolist());values.append(a['values'])
        answer=np.column_stack(values)
        if len(set(names))!=len(names) or not np.isfinite(answer).all() or answer.shape!=(len(ids),len(names)):
            raise ValueError('Incomplete competitor field')
        dest=folder/'predictions'/(group+'.npz')
        save_npz(dest,dict(ids=ids,names=np.array(names),values=np.clip(answer,0,1)))
        registry[group]=dict(issued=digest(dest),sources=sources,models=len(names),rows=len(ids))
    save_json(folder/'issued.json',dict(groups=registry,registration=digest(folder/'registration.md'),
              area_clock=digest(folder/'area_clock.md'),held_p21_decoded=0))


if __name__=='__main__':
    action,path=sys.argv[1:3]
    {'prepare':prepare,'conventional':conventional,'collect':collect}[action](Path(path).resolve())
