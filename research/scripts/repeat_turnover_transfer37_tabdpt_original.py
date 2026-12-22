"""Issue a genuine TabDPT full-distribution matrix with resumable, provenance-checked CPU forwards."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_transfer37_tabdpt_packets import load_issuer,TAGS


def tensor_hash(x):
    a=x.detach().cpu().contiguous().numpy()
    h=hashlib.sha256(repr((a.dtype.str,a.shape)).encode());h.update(memoryview(a).cast('B'));return h.hexdigest()


def compare(observed,original):
    if observed.shape!=original.shape or observed.shape[1]!=2 or not (np.isfinite(observed).all() and np.isfinite(original).all()):
        raise ValueError('Different historical comparator coverage')
    errors=abs(observed-original)
    return dict(rows=len(errors),maximum=errors.max(axis=0).tolist(),mean=errors.mean(axis=0).tolist(),
                passed=bool(errors.max()<=2e-5 and (errors.mean(axis=0)<=2e-6).all()))


def issue(study,stage,site,tag,pilot=0):
    import torch
    from tabdpt.model import TabDPTModel
    spec=json.loads((stage/'source_packets.json').read_text());issuer,origin=load_issuer(study)
    weights=stage.parent/'public_cache/tabdpt1_3.safetensors'
    expected=next(r for r in spec['sites'][site]['contracts'] if r['tag']==tag)
    packet=stage/(site+'_'+tag+'_packet.npz')
    if digest(packet)!=expected['sha256'] or digest(origin)!=spec['issuer'] or digest(Path(sys.modules[issuer.public.__module__].__file__))!=spec['public']:
        raise ValueError('Changed original inputs or regressor recipe')
    if digest(weights)!='97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb':raise ValueError('Changed original checkpoint')
    if site=='nagoya' and not json.loads((stage/'cambridge_accepted.json').read_text())['passed']:raise ValueError('Missing historical Cambridge parity')
    key=site+'_'+tag+(f'_pilot_{pilot}' if pilot else '')
    out=stage/(key+'_forecast.npz');raw=stage/'raw'/key;raw.mkdir(parents=True,exist_ok=True)
    records=[];dup=[]
    with np.load(packet) as b:
        x=b['x'];y=b['y'];q=b['q'];ids=b['ids'];train=b['train_ids']
    if pilot: q=q[:pilot];ids=ids[:pilot]
    original_forward=TabDPTModel.forward
    with open('/tmp/vcell-balanced-erk-reference.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        def checked(self,*,x_src,y_src,is_cls):
            if is_cls:raise ValueError('Unexpected public classification head')
            number=len(records);path=raw/f'{number:03d}.npz';side=path.with_suffix('.json')
            x_digest=tensor_hash(x_src);y_digest=tensor_hash(y_src)
            if side.is_file():
                rec=json.loads(side.read_text())
                if (rec['x'],rec['y'],rec['output'])!=(x_digest,y_digest,digest(path)):raise ValueError('Changed source or stored raw forward')
                with np.load(path) as b:answer=torch.from_numpy(b['raw'])
            else:
                answer=original_forward(self,x_src=x_src,y_src=y_src,is_cls=is_cls)
                values=answer.detach().cpu().contiguous().numpy()
                if values.ndim!=3 or values.shape[1:]!=(1,2064) or not np.isfinite(values).all():raise ValueError('Invalid native regression array')
                save_npz(path,dict(raw=values))
                rec=dict(x=x_digest,y=y_digest,output=digest(path),index=number,rows=len(values),packet=digest(packet))
                save_json(side,rec)
            if number==0:
                repeated=original_forward(self,x_src=x_src,y_src=y_src,is_cls=is_cls)
                np.testing.assert_equal(answer.detach().numpy(),repeated.detach().numpy());dup.append(tensor_hash(repeated))
            records.append(rec)
            if len(records)%2==0:
                fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(.025);fcntl.flock(lock,fcntl.LOCK_EX)
            return answer
        with patch.object(TabDPTModel,'forward',checked):
            predictions=issuer.public(x,y,q,'tabdpt',weights)
    if len(records)!=8*((len(q)+255)//256) or sum(r['rows'] for r in records)!=8*len(q) or set(predictions)!={'mean','median'} or len(dup)!=1:
        raise ValueError(('Incomplete original ensembles',len(records),len(q)))
    names=['mean','median'];values=np.column_stack([predictions[k] for k in names])
    save_npz(out,dict(names=np.asarray(names),values=values,ids=ids,train_ids=train))
    cert=dict(output=digest(out),input=digest(packet),weights=digest(weights),official=spec['public'],source_issuer=spec['issuer'],rows=len(ids),forwards=records,repeated_native=dup[0])
    if site=='cambridge':
        if tag!='full_direct':raise ValueError('Wrong historical parity design')
        historical=study/'models/cambridge_tabdpt.npz'
        with np.load(historical) as prev:
            np.testing.assert_equal(ids,prev['ids'][:len(ids)])
            refs=prev['values'][:len(ids),[prev['names'].tolist().index('full/direct/'+k) for k in names]]
        check=compare(np.clip(values,0,1),refs);cert['historical_comparison']=check
        if check['passed']:save_json(stage/'cambridge_accepted.json',dict(**check,original=digest(historical),source=digest(packet),measured=digest(out)))
    save_json(out.with_suffix('.json'),cert)
    print(key,len(ids),len(records),cert.get('historical_comparison'),flush=True)


def canonical(study,stage):
    import os,tempfile
    issuer,origin=load_issuer(study);records=json.loads((stage/'source_packets.json').read_text())
    calls=[]
    def replay(x,y,q,task,weights):
        tag=TAGS[len(calls)];packet=stage/('nagoya_'+tag+'_packet.npz');forecast=stage/('nagoya_'+tag+'_forecast.npz')
        receipt=json.loads(forecast.with_suffix('.json').read_text())
        if digest(packet)!=receipt['input'] or digest(forecast)!=receipt['output'] or task!='tabdpt':raise ValueError(tag)
        with np.load(packet) as p,np.load(forecast) as f:
            for k,actual in [('x',x),('y',y),('q',q)]:np.testing.assert_equal(p[k],actual)
            np.testing.assert_equal(p['ids'],f['ids'])
            calls.append(tag);return dict(zip(f['names'],f['values'].T))
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        tmp=Path(tmp);(tmp/'models').mkdir();name='nagoya_features.npz';os.link(study/'models'/name,tmp/'models'/name)
        with patch.object(issuer,'public',replay):issuer.issue(tmp,'nagoya','tabdpt',None)
        if calls!=TAGS:raise ValueError('Missing original TabDPT designs')
        name='nagoya_tabdpt.npz';output=study/'models'/name
        with np.load(tmp/'models'/name) as b:
            if b['values'].shape!=(3757,12):raise ValueError('Incomplete original protein field')
            if output.exists():
                with np.load(output) as old:
                    for k in b.files:np.testing.assert_equal(b[k],old[k])
            else:os.link(tmp/'models'/name,output)
    save_json(stage/'complete.json',dict(output=digest(output),original=records['issuer'],public=records['public'],calls=calls,
        inputs=digest(stage/'source_packets.json'),raw_values=sum(3757*8*2064 for _ in calls)))


if __name__=='__main__':
    args=sys.argv[1:];study,stage=map(Path,args[1:3])
    if args[0]=='canonical':canonical(study,stage)
    else:issue(study,stage,args[3],args[4],int(args[5]))
