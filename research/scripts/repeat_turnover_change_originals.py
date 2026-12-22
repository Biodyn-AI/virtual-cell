"""Issue genuine published regressors for signed changes and preserve the original TabDPT physical tensors."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def run(stage,post,label,engine):
    import repeat_turnover_sparse_predict as original
    import torch

    p=stage/(label+'_packet.npz')
    meta=json.loads(p.with_suffix('.json').read_text())
    registry=json.loads((stage/'source_packets.json').read_text())
    root=post.parents[1]/registry['families'][meta['family']]
    if registry['cases'].get(label)!=meta['packet']:raise ValueError('Source registry and case disagree')
    if (digest(p)!=meta['packet'] or meta['held_protein_outcomes'] or engine not in meta['engines'] or
            digest(Path(original.__file__))!=digest(root/'repro/repeat_turnover_sparse_predict.py')):
        raise ValueError('Different prospective design or native wrapper')
    with np.load(p) as b:x,y,q,ids,train=(b[k] for k in ('x','y','q','ids','train_ids'))
    sources={};traces=[];quant=[];chunk_sizes=[];native=post/'public_cache'
    info=post/'f76_fast_original/hydrated_originals.json';cache=Path(json.loads(info.read_text())['directory'])
    if (cache/'cache_verification.json').read_bytes()!=info.read_bytes():raise ValueError('Original inference cache changed')
    target=stage/'public'/(label+'_'+engine+'.npz');target.parent.mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock_path=os.environ.get('VCELL_TURNOVER_CHUNK_LOCK','/tmp/vcell-balanced-erk-reference.lock')
        lock=stack.enter_context(open(lock_path,'a'));fcntl.flock(lock,fcntl.LOCK_EX)
        def yield_core():
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(.03);fcntl.flock(lock,fcntl.LOCK_EX)
        if engine=='tabdpt':
            from tabdpt.model import TabDPTModel
            from repeat_turnover_transfer37_tabdpt_original import tensor_hash
            weights=native/'tabdpt1_3.safetensors'
            if digest(weights)!='97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb':raise ValueError(engine)
            sources['weights']=digest(weights)
            raw=stage/'raw_tabdpt'/label;raw.mkdir(exist_ok=True,parents=True)
            forward=TabDPTModel.forward
            def measured(model,*,x_src,y_src,is_cls):
                if is_cls:raise ValueError('Unexpected classifier')
                j=len(traces);rec=raw/f'{j:03d}.npz';side=rec.with_suffix('.json')
                hx,hy=tensor_hash(x_src),tensor_hash(y_src)
                if side.exists():
                    row=json.loads(side.read_text())
                    if row['x']!=hx or row['y']!=hy or digest(rec)!=row['output'] or row['packet']!=meta['packet']:raise ValueError(j)
                    with np.load(rec) as v:out=torch.from_numpy(v['raw'])
                else:
                    out=forward(model,x_src=x_src,y_src=y_src,is_cls=is_cls)
                    arr=out.detach().cpu().contiguous().numpy()
                    if arr.ndim!=3 or arr.shape[1:]!=(1,2064) or not np.isfinite(arr).all():raise ValueError('Invalid native head')
                    save_npz(rec,dict(x_src=x_src.detach().cpu().contiguous().numpy(),y_src=y_src.detach().cpu().contiguous().numpy(),raw=arr))
                    row=dict(x=hx,y=hy,output=digest(rec),index=j,rows=len(arr),packet=meta['packet']);save_json(side,row)
                if j==0:
                    duplicate=forward(model,x_src=x_src,y_src=y_src,is_cls=is_cls)
                    torch.testing.assert_close(out,duplicate,rtol=0,atol=0)
                traces.append(row);yield_core();return out
            stack.enter_context(patch.object(TabDPTModel,'forward',measured))
        elif engine.startswith('kumo_'):
            import repeat_kumo_regression as sdk
            if digest(Path(sdk.__file__))!=digest(root/'repro/repeat_kumo_regression.py'):raise ValueError('Different original Kumo predictor')
            size=engine.split('_')[1];weights=cache/'hub';sources['weights']=sdk.CHECKPOINTS[size]
            native_summary=sdk.summarize_quantiles
            def summaries(raw):
                values=native_summary(raw);quant.append(raw.copy());chunk_sizes.append(len(raw))
                np.testing.assert_array_equal(values['median'],raw[:,499]);np.testing.assert_equal(values['quantile_average'],raw.mean(axis=1))
                yield_core();return values
            stack.enter_context(patch.object(sdk,'summarize_quantiles',summaries))
        elif engine=='tabicl':
            from tabicl import TabICLRegressor
            import repeat_tabicl_regression as sdk
            if digest(Path(sdk.__file__))!=digest(root/'repro/repeat_tabicl_regression.py'):raise ValueError('Different original TabICL predictor')
            weights=cache/'tabicl-regressor-v2-20260212.ckpt';sources['weights']=digest(weights)
            if sources['weights']!=json.loads(info.read_text())['items'][weights.name]['sha256']:raise ValueError('Changed TabICL checkpoint')
            predict=TabICLRegressor.predict
            def checked(model,features,**kwargs):
                answer=predict(model,features,**kwargs);chunk_sizes.append(len(features));yield_core();return answer
            stack.enter_context(patch.object(TabICLRegressor,'predict',checked))
        else:raise ValueError(engine)
        output=original.public(x,y,q,engine,weights)
    if engine=='tabdpt':
        if len(traces)<8 or sum(r['rows'] for r in traces)!=8*len(ids):raise ValueError('Incomplete eight-member raw field')
    elif sum(chunk_sizes)!=len(ids):raise ValueError('Wrong number of native predictions')
    names=sorted(output)
    values=np.column_stack([output[n] for n in names])
    if len(names)!=2 or values.shape!=(len(ids),2) or not np.isfinite(values).all():raise ValueError('Incomplete point estimates')
    result=dict(names=np.array([engine+'/'+n for n in names]),values=values,ids=ids,train_ids=train)
    if quant:result['quantiles']=np.concatenate(quant)
    save_npz(target,result)
    save_json(target.with_suffix('.json'),dict(output=digest(target),packet=meta['packet'],source=meta['registration'],
              wrapper=digest(Path(original.__file__)),rows=len(ids),sources=sources,raw_forwards=traces,
              queries=chunk_sizes,held_outcomes_read=0))


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
