"""Issue local p21 calibration folds and emit all native weights, controls, and predictions on Linux."""
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_p21_adaptive_rank import NOMINEE
from repeat_p27_issue import packets
from repeat_p27_score import freeze,score
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def issue(folder,site,adapter):
    source=folder/(site+'_pooled_packet.npz')
    meta=json.loads(source.with_suffix('.json').read_text())
    if meta['packet']!=digest(source) or meta['query_p21_read']:raise ValueError('Different receiving packet')
    label=folder/(site+'_calibration.npz');roster=folder/(site+'_roster.npz')
    if digest(label)!=meta['calibration'] or digest(roster)!=meta['roster']:raise ValueError('Locked calibration or roster changed')
    p53=folder.parent;core=p53/'cross_sectional_87/native.npz';timing=p53/'p21_external_phase_occupancy/phase_sources.json'
    sm=json.loads(timing.read_text())
    if digest(core)!=sm['native']:raise ValueError('Original Barr model state differs')
    with np.load(source) as b,np.load(label) as c,np.load(roster) as r,np.load(core) as g:
        ids,train=b['ids'],b['train_ids'];t,h=b['train_wells'],b['query_wells'];cal=r['role']=='calibration'
        np.testing.assert_array_equal(r['ids'][cal],c['ids'])
        folds=np.zeros(len(c['ids']),int)
        for well in np.unique(r['wells'][cal]):
            row=np.flatnonzero(r['wells'][cal]==well)
            if len(row)!=32:raise ValueError('Different originally assigned fold')
            folds[row]=np.arange(32)%4
        indices={n:i for i,n in enumerate(c['ids'])};use=[indices[v] for v in train]
        packet=io.BytesIO()
        np.savez_compressed(packet,x=b['x'][:,:3],raw=c['observed'][use],q=b['q'][:,:3],t=t,h=h,folds=folds[use],
                            phase=sm['records']['RPE']['balanced_occupancy'],**dict(g))
    script=Path(__file__);phase=script.with_name('repeat_p21_phase_occupancy.py')
    models=script.with_name('repeat_p27_predict.py');stack=script.with_name('repeat_p21_adaptive_rank.py')
    program=phase.read_text()+'\n'+models.read_text().split('def estimate(')[0].replace('from repeat_p21_lang_projection import native_projection','')
    program+='\n'+stack.read_text().replace('from repeat_p21_phase_occupancy import projection','').replace('from repeat_p27_predict import corrected,direct','')
    program+="""
import io,sys,json
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    curves={n:b[n] for n in ('intact','clearance_disabled','p53_disabled')}
    bank,info,oof=estimate(b['x'],b['raw'],b['q'],b['t'],b['h'],b['folds'],curves,b['phase'])
    tmp=io.BytesIO();np.savez_compressed(tmp,names=np.array(list(bank)),values=np.column_stack(list(bank.values())),
        oof_names=np.array(list(oof)),oof=np.column_stack(list(oof.values())),weights=np.asarray(json.dumps(info)),folds=b['folds'])
sys.stdout.buffer.write(tmp.getvalue())
"""
    for attempt in range(5):
        try:
            raw=remote(adapter,program,packet.getvalue());break
        except subprocess.CalledProcessError as e:
            if e.returncode!=255 or attempt==4:raise
            time.sleep(20)
    dst=folder/(site+'_conventional.npz');audit=folder/(site+'_crossfitted.npz');weights=folder/(site+'_weights.json')
    with np.load(io.BytesIO(raw)) as out:
        names=out['names'];values=out['values'];oof=out['oof']
        if (len(set(names))!=129 or NOMINEE not in names or values.shape!=(len(ids),129) or oof.shape!=(len(train),93) or
                not np.isfinite(values).all() or not np.isfinite(oof).all()):raise ValueError('Missing precommitted estimate')
        save_npz(dst,dict(ids=ids,train_ids=train,names=names,values=values))
        save_npz(audit,dict(train_ids=train,folds=out['folds'],names=out['oof_names'],values=oof))
        save_json(weights,json.loads(str(out['weights'])))
    save_json(dst.with_suffix('.json'),dict(output=digest(dst),packet=digest(source),curves=digest(core),timing=digest(timing),
             weights=digest(weights),crossfitted=digest(audit),recipes={p.name:digest(p) for p in (script,phase,models,stack)},
             query_p21_read=0,host='ihor1',methods=129))


if __name__=='__main__':
    mode,folder=sys.argv[1:3];folder=Path(folder).resolve()
    if mode=='packets':packets(folder,sys.argv[3],'p21')
    elif mode=='issue':issue(folder,sys.argv[3],Path(sys.argv[4]))
    elif mode=='freeze':
        extra=['disjoint.json']+[s+'_'+k for s in ('unc','cambridge') for k in ('crossfitted.npz','weights.json')]
        freeze(folder,NOMINEE,137,'p21',extra)
    elif mode=='score':score(folder,Path(sys.argv[3]),NOMINEE,102,137)
    else:raise ValueError(mode)
