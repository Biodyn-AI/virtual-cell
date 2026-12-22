"""Issue and score the original Lang and empirical cycle alternatives using the F102 physical roster."""
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_p21_adaptive_rank import MEMBERS,NOMINEE
from repeat_p27_score import receive
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json


def issue(folder,site,adapter):
    source=folder.parent/'p21_local_adaptation_102';historical=folder.parent/'p21_external_lang'
    if (source/(site+'_held.npz')).exists():raise ValueError('Primary cohort already opened')
    profile=historical/'external_profiles.npz';check=historical/'harvard_model.json'
    prim=source/(site+'_conventional.npz');oof=source/(site+'_crossfitted.npz')
    meta=json.loads(prim.with_suffix('.json').read_text())
    early=source/(site+'_pooled_packet.npz');cal=source/(site+'_calibration.npz');s1=json.loads(early.with_suffix('.json').read_text())
    timings=folder.parent/'p21_external_phase_occupancy/phase_sources.json'
    if (digest(profile)!=json.loads(check.read_text())['profiles'] or digest(prim)!=meta['output'] or digest(oof)!=meta['crossfitted'] or
            digest(early)!=meta['packet'] or digest(cal)!=s1['calibration'] or meta['query_p21_read']):
        raise ValueError('Invalid native source or original calibration component')
    times=json.loads(timings.read_text())['records']['RPE']['mean_hours']
    with np.load(early) as b,np.load(cal) as c,np.load(prim) as q,np.load(oof) as f,np.load(profile) as g:
        ids=b['ids'];train=b['train_ids'];means={r:i for i,r in enumerate(c['ids'])}
        np.testing.assert_equal(train,f['train_ids']);np.testing.assert_equal(ids,q['ids'])
        labels=[*MEMBERS,'intact_both'];fit=np.column_stack([f['values'][:,f['names'].tolist().index(k)] for k in labels])
        test=np.column_stack([q['values'][:,q['names'].tolist().index(k)] for k in labels])
        reference=q['values'][:,q['names'].tolist().index(NOMINEE)]
        tmp=io.BytesIO()
        np.savez_compressed(tmp,x=b['x'][:,:3],q=b['q'][:,:3],t=b['train_wells'],h=b['query_wells'],folds=f['folds'],
             raw=c['observed'][[means[r] for r in train]],members=np.asarray(labels),oof=fit,query=test,durations=times,**dict(g))
    scripts=Path(__file__).parent
    core=(scripts/'repeat_p27_predict.py').read_text().split('def direct(')[0].replace('from repeat_p21_lang_projection import native_projection','')
    adapt=(scripts/'repeat_p21_adaptive_rank.py').read_text().split('def bases(')[0].replace('from repeat_p21_phase_occupancy import projection','').replace('from repeat_p27_predict import corrected,direct','')
    lang=(scripts/'repeat_p21_adaptive_lang.py').read_text().replace('from repeat_p21_adaptive_rank import MEMBERS,adaptive,percentiles','').replace('from repeat_p27_predict import corrected','')
    program=core+'\n'+adapt+'\n'+(scripts/'repeat_p21_lang_projection.py').read_text()+'\n'+lang+'''
import io,sys,json
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    histories=np.vstack([b['x'],b['q']]);curves={}
    for source in ('native','empirical'):
        for method,dna in [('prb',False),('prb_dna',True)]:
            curves[source+'_'+method]=native_projection(histories,b[source+'_prb'],b[source+'_p21'],dna,b['durations'])
    names=b['members'].tolist();oof=dict(zip(names,b['oof'].T));query=dict(zip(names,b['query'].T))
    predictions,weights,cv,repeat=calibrated_profiles(b['x'],b['raw'],b['q'],b['t'],b['h'],b['folds'],curves,oof,query)
    buff=io.BytesIO();np.savez_compressed(buff,names=np.array(list(predictions)),values=np.column_stack(list(predictions.values())),
        weights=np.asarray(json.dumps(weights)),oof_names=np.array(list(cv)),oof=np.column_stack(list(cv.values())),repeat=repeat)
sys.stdout.buffer.write(buff.getvalue())
'''
    for attempt in range(5):
        try:payload=remote(adapter,program,tmp.getvalue());break
        except subprocess.CalledProcessError as e:
            if e.returncode!=255 or attempt==4:raise
            time.sleep(20)
    dst=folder/(site+'_models.npz');proof=folder/(site+'_calibration_folds.npz');w=folder/(site+'_weights.json')
    with np.load(io.BytesIO(payload)) as out:
        names=out['names'];values=out['values'];delta=float(np.max(abs(out['repeat']-reference)))
        if len(set(names))!=56 or values.shape!=(len(ids),56) or not np.isfinite(values).all() or delta>2e-10:raise ValueError('Source bank or original Barr stack differs')
        save_npz(dst,dict(ids=ids,names=names,values=values));save_npz(proof,dict(train_ids=train,values=out['oof'],names=out['oof_names']))
        save_json(w,json.loads(str(out['weights'])))
    save_json(dst.with_suffix('.json'),dict(output=digest(dst),registration=digest(folder/'registration.md'),held_p21_read=0,source=digest(early),
             parent_query=meta['output'],parent_oof=meta['crossfitted'],weights=digest(w),supplement_oof=digest(proof),native_profiles=digest(profile),
             phase=digest(timings),reference_error={'nominee':delta},engine='ihor1'))


def score(folder,adapter):
    main=folder.parent/'p21_local_adaptation_102';rows={}
    for site in ('unc','cambridge'):
        if not (folder/(site+'_estimates.json')).exists():receive(main,site,adapter,False,folder,NOMINEE,102)
        expanded=json.loads((folder/(site+'_estimates.json')).read_text());original=json.loads((main/(site+'_estimates.json')).read_text())
        if len(expanded['methods'])!=193:raise ValueError('Incomplete expanded roster')
        for k,r in original['methods'].items():
            for m in ['spearman','mae','concordance','pearson_of_ranks_95','nominee_minus_method_95']:
                np.testing.assert_allclose(expanded['methods'][k][m],r[m],atol=2e-13,rtol=0)
        rows[site]=expanded
    tail=all(row['gap']>1e-13 for row in rows.values())
    if tail:
        for site in rows:
            if not (folder/(site+'_familywise.json')).exists():receive(main,site,adapter,True,folder,NOMINEE,102)
    save_json(folder/'held_results.json',dict(primary=digest(main/'held_results.json'),issue=digest(folder/'issue_restore.json'),
             candidates=193,nominee=NOMINEE,additional=56,tail=tail,groups=rows))


if __name__=='__main__':
    mode,location,slot=sys.argv[1:4];location=Path(location).resolve();slot=Path(slot)
    if mode=='issue':issue(location,sys.argv[4],slot)
    elif mode=='score':score(location,slot)
    else:raise ValueError(mode)
