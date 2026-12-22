"""Replay the three historical protein experiments using the registered equal-input designs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from repeat_turnover_arrested104_comparators import CONTROLS, ENGINES
from repeat_turnover_arrested104_inputs import designs
from repeat_turnover_arrested104_release import insert
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import physical_target
from repeat_turnover_sparse_source import save_json, save_npz


SITES=('colorado','padova','colorado_diff')
SOURCE='2026-12-07-repeat-turnover-multichemistry'
PROSPECTIVE='2026-12-08-repeat-arrested-rate-turnover'
POST='2026-12-07-repeat-tabdpt-gpu/post_reboot'


def prepare(study):
    analyses=study.parent; originals=study/'originals'; originals.mkdir(parents=True,exist_ok=True)
    historical=analyses/POST/'protein_arrested_rate_development'
    plan=Path(__file__).parents[1]/'docs/repeat_turnover_arrested_historical_public.md'
    shutil.copyfile(plan,study/'registration.md'); registration=digest(plan)
    source=study/'repro';source.mkdir(exist_ok=True)
    for name in ('repeat_turnover_sparse_predict.py','repeat_kumo_regression.py','repeat_tabicl_regression.py'):
        shutil.copyfile(analyses/PROSPECTIVE/'repro'/name,source/name)
    cases={};inputs={}
    for site in SITES:
        p=historical/(site+'_packet.npz');features=analyses/SOURCE/'models'/(site+'_features.npz')
        cert=json.loads((historical/(site+'_forecast.json')).read_text())
        if digest(p)!=cert['packet']:
            raise ValueError('Historical arrested-rate packet changed')
        with np.load(p) as b,np.load(features) as f:
            tr,qu=f['train'],f['test'];train,ids=b['train_ids'],b['ids']
            np.testing.assert_equal(train,f['ids'][tr]);np.testing.assert_equal(ids,f['ids'][qu])
            if np.isfinite(f['y'][qu]).any():
                raise ValueError('Numerical model inputs expose a held target')
            layouts=designs(b['oof'],b['query'],b['target'],b['train_rates'],b['query_rates'],b['folds'],f['full'][tr],f['full'][qu])
            for name,(x,q,ix,iq) in layouts.items():
                for role in ('direct','residual'):
                    label=site+'_'+name+'_'+role;packet=study/'packets'/(label+'.npz')
                    y=b['target'][ix]-(b['oof'][ix,0] if role=='residual' else 0)
                    offset=b['query'][iq,0] if role=='residual' else np.zeros(len(iq))
                    save_npz(packet,dict(x=x,q=q,y=y,ids=ids[iq],train_ids=train[ix],offset=offset,
                                         query_rows=iq,all_ids=ids,fallback=b['fallback']))
                    path=originals/(label+'_packet.npz')
                    if not path.exists():os.link(packet,path)
                    if digest(path)!=digest(packet):raise ValueError('Mismatched physical request')
                    cases[label]=digest(path)
                    save_json(path.with_suffix('.json'),dict(packet=cases[label],registration=registration,family='historical',
                                engines=list(ENGINES),held_protein_outcomes=0))
        inputs[site]=dict(packet=digest(p),features=digest(features),previous_held_scores_already_available=True)
    save_json(originals/'source_packets.json',dict(families={'historical':study.name},cases=cases,engines=list(ENGINES),
              conventional=list(CONTROLS),inputs=inputs,registration=registration))


def dispatch(study):
    analyses=study.parent;post=analyses/POST;stage=study/'originals'
    # Historical forecasts wait for the full, protected prospective field.
    while not (analyses/PROSPECTIVE/'numerical_recovery.json').is_file():time.sleep(30)
    registry=json.loads((stage/'source_packets.json').read_text())
    cache=Path(json.loads((post/'f76_fast_original/hydrated_originals.json').read_text())['directory'])
    repo=Path(__file__).parent
    deps=[repo,cache/'runtime',post/'f41_balanced/qualification/source',analyses/'2026-12-07-repeat-matrix/analog/tabdpt/runtime',
          analyses/'2026-12-06-repeat-painting/foundation/runtime',analyses/'2026-12-06-repeat-drug/tabicl/tree_runtime']
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,deps)),HF_HUB_CACHE=str(cache/'hub'),HF_HUB_OFFLINE='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',
             OMP_THREAD_LIMIT='1',OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0',PYTHONDONTWRITEBYTECODE='1')
    (stage/'footprint').mkdir(exist_ok=True);(stage/'public').mkdir(exist_ok=True)
    for engine in ('conventional',*ENGINES):
        for label in registry['cases']:
            tag=label+'_'+engine
            if (stage/'public'/(tag+'.json')).is_file():continue
            if engine=='conventional':
                cmd=[repo/'repeat_turnover_arrested104_comparators.py','conventional',study,label]
                cap=.9;guard='/tmp/vcell-balanced-erk-reference.lock'
            else:
                cmd=[repo/'repeat_turnover_change_originals.py',stage,post,label,engine]
                cap=5 if engine=='kumo_large' else (2.5 if engine in ('tabicl','kumo_medium') else 1.5)
                guard='/tmp/vcell-bounded-diagnostic.lock' if cap>1.5 else '/tmp/vcell-kumo-erk-resident-footprint.lock'
            env['VCELL_JOB_LOCK']=guard
            with (stage/'footprint'/(tag+'.log')).open('ab') as log:
                subprocess.run(list(map(str,[sys.executable,post/'guard_job.py',cap,stage/'footprint'/(tag+'.json'),
                              '/usr/bin/nice','-n','10',sys.executable,'-u',*cmd])),check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
    score(study)


def score(study):
    analyses=study.parent;historical=analyses/POST/'protein_arrested_rate_development';root=analyses/SOURCE
    original=json.loads((historical/'comparison.json').read_text())['sites']
    scores=json.loads((root/'scores.json').read_text())['sites']
    registry=json.loads((study/'originals/source_packets.json').read_text());reports={}
    for site in SITES:
        truth=root/(site+'_truth.npz')
        if digest(truth)!=scores[site]['truth_sha256']:raise ValueError('Historical physical values differ')
        with np.load(truth) as t,np.load(historical/(site+'_packet.npz')) as x:
            ids=x['ids'];indices=dict(zip(t['ids'],range(len(t['ids'])),strict=True))
            y=physical_target(t['late'][[indices[g] for g in ids]],np.arange(t['late'].shape[1]))
            covered=np.isfinite(x['query_rates']);strict=x['strict']
        scopes={'all':np.isfinite(y),'matched':np.isfinite(y)&covered,'all_mapped':np.isfinite(y)&strict,'absent':np.isfinite(y)&~covered}
        errors={scope:dict(original[site]['scopes'][scope]['mae']) for scope in scopes};provenance={}
        for layout in ('covered','all','raw'):
            for role in ('direct','residual'):
                tag=site+'_'+layout+'_'+role;packet=study/'packets'/(tag+'.npz')
                if digest(packet)!=registry['cases'][tag]:raise ValueError('Frozen packet differs')
                with np.load(packet) as b:
                    np.testing.assert_equal(ids,b['all_ids'])
                    for engine in (*ENGINES,'conventional'):
                        bank=study/'originals/public'/(tag+'_'+engine+'.npz')
                        side=json.loads(bank.with_suffix('.json').read_text())
                        if side['output']!=digest(bank) or side['packet']!=registry['cases'][tag]:
                            raise ValueError('Numerical field differs')
                        with np.load(bank) as a:
                            np.testing.assert_equal(a['ids'],ids[b['query_rows']]);np.testing.assert_equal(a['train_ids'],b['train_ids'])
                            values=insert(a['values'],b['query_rows'],b['offset'],b['fallback'])
                            names=['augmented/'+layout+'_'+role+'/'+n for n in a['names'].tolist()]
                        for scope,mask in scopes.items():
                            errors[scope].update(zip(names,np.abs(values[mask]-y[mask,None]).mean(0).tolist(),strict=True))
                        provenance[bank.name]=side['output']
        summaries={}
        for scope,mae in errors.items():
            native='arrested_rate_stack';best=min((n for n in mae if n!=native),key=mae.__getitem__)
            summaries[scope]=dict(observed=int(scopes[scope].sum()),mae=mae,strongest=best,rank=1+sum(v<mae[native]-1e-12 for v in mae.values()))
        reports[site]=dict(scopes=summaries,bank_sha256=provenance)
    save_json(study/'comparison.json',dict(historical=True,registration=registry['registration'],sites=reports))


if __name__=='__main__':
    {'prepare':prepare,'dispatch':dispatch,'score':score}[sys.argv[1]](Path(sys.argv[2]).resolve())
