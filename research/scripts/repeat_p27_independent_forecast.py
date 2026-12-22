"""Issue independently sourced biological predictions on the same prospective p27 cells."""
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_p21_lang_projection import native_projection
from repeat_p27_predict import corrected
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def single_map(x,y,q,t,h,rb,p27,extra,durations):
    p=native_projection(np.vstack([x,q]),rb,p27,True,durations)
    out=corrected(x,y,q,t,h,p[:len(x)],p[len(x):])
    return {**out,**{k+'_blend':.5*(value+extra) for k,value in out.items()}}


def issue(folder,site,adapter):
    rank=folder.parent/'p27_local_rank_99';base=rank/(site+'_pooled_packet.npz')
    models=rank/(site+'_conventional.npz');prior=json.loads(models.with_suffix('.json').read_text())
    if (digest(base)!=prior['packet'] or digest(models)!=prior['output'] or prior['query_p27_read'] or
            (rank/(site+'_held.json')).exists()):raise ValueError('Different or opened primary release')
    maps={};signed={}
    for model in ('gerard','conradie'):
        spec=folder/(model+'_verified.json');p=folder/(model+'_profile.npz');proof=json.loads(spec.read_text())
        if digest(p)!=proof['profile'] or digest(folder/'registration.md')!=proof['plan']:raise ValueError(model)
        signed[model]=digest(spec)
        with np.load(p) as g:
            for k in g.files:
                if k!='p27':
                    maps[model+'_'+k+'_rb']=g[k];maps[model+'_'+k+'_p27']=g['p27']
    reference=rank/'profiles.npz'
    if digest(reference)!=prior['profiles']:raise ValueError('Different Lang control')
    with np.load(reference) as g:maps['control_rb']=g['intact_prb'];maps['control_p27']=g['intact_p27']
    timing=rank.parent/'p21_external_phase_occupancy/phase_sources.json'
    if digest(timing)!=prior['durations']:raise ValueError('Changed RPE timing')
    with np.load(base) as b,np.load(models) as m:
        names=m['names'].tolist();ids,train=b['ids'],b['train_ids'];standard=m['values']
        np.testing.assert_array_equal(m['ids'],ids);np.testing.assert_array_equal(m['train_ids'],train)
        buffer=io.BytesIO()
        np.savez_compressed(buffer,x=b['x'][:,:3],y=b['y'],q=b['q'][:,:3],t=b['train_wells'],h=b['query_wells'],
                            extra=standard[:,names.index('extra_average')],durations=json.loads(timing.read_text())['records']['RPE']['mean_hours'],**maps)
    src=Path(__file__)
    aux=src.with_name('repeat_p21_lang_projection.py')
    corr=src.with_name('repeat_p27_predict.py').read_text()
    program='import io,sys\n'+aux.read_text()+corr[corr.index('def quadratic('):corr.index('def direct(')]
    code=src.read_text();program+=code[code.index('def single_map('):code.index('def issue(')]
    program+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    keys=[k[:-3] for k in b.files if k.endswith('_rb')]
    out={}
    for tag in keys:
        controls=single_map(b['x'],b['y'],b['q'],b['t'],b['h'],b[tag+'_rb'],b[tag+'_p27'],b['extra'],b['durations'])
        out.update({tag+'_'+n:v for n,v in controls.items()})
    tmp=io.BytesIO();np.savez_compressed(tmp,names=np.array(list(out)),values=np.column_stack(list(out.values())))
sys.stdout.buffer.write(tmp.getvalue())
"""
    for attempt in range(5):
        try:
            raw=remote(adapter,program,buffer.getvalue());break
        except subprocess.CalledProcessError as e:
            if e.returncode!=255 or attempt==4:raise
            time.sleep(20)
    with np.load(io.BytesIO(raw)) as out:
        new=out['names'].tolist();v=out['values']
    if v.shape!=(len(ids),40) or not np.isfinite(v).all():raise ValueError('Incomplete original and control field')
    err={}
    for k in ('raw','pooled','local','both'):
        label='intact_corrected' if k=='both' else 'intact_'+k
        blend='intact_blend' if k=='both' else label+'_blend'
        for a,b in [('control_'+k,label),('control_'+k+'_blend',blend)]:
            gap=np.max(abs(v[:,new.index(a)]-standard[:,names.index(b)]))
            if gap>2e-10:raise ValueError(('Different physical reference',b,gap))
            err[b]=float(gap)
    keep=np.array([not n.startswith('control_') for n in new])
    dest=folder/(site+'_models.npz')
    save_npz(dest,dict(ids=ids,train_ids=train,names=np.array(new)[keep],values=v[:,keep]))
    save_json(dest.with_suffix('.json'),dict(output=digest(dest),packet=digest(base),primary=digest(models),curves=signed,
              registration=digest(folder/'registration.md'),reference_error=err,held_p27_read=0,host='ihor1'))


if __name__=='__main__':issue(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
