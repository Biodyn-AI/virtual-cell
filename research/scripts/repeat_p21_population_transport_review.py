"""Issue population-based p21 forecasts on historical earlier traces and score their two factors."""
import inspect
import io
import json
from pathlib import Path
import sys
import time
from subprocess import CalledProcessError

import numpy as np
from scipy.stats import rankdata
from repeat_p21_probability109 import LEVELS,boost_quantiles
from repeat_p21_probability109_issue import SOURCE,checked,native_deciles,stream_packet
from repeat_p21_probability_review import remote
from repeat_p21_published_hill import kalman,transfer
from repeat_p53_feedback import scales
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

NOMINEE='ensemble/published_turnover'


def evaluate(q,target,width):
    error=(target[:,None]-q)/width[:,None]
    return np.mean(np.abs(error)/2+(LEVELS-.5)*error,axis=1)


def report(pred,target,width):
    names=list(pred);matrix=np.column_stack([evaluate(pred[k],target,width) for k in names])
    mean=matrix.mean(0);j=names.index(NOMINEE);others=np.flatnonzero(np.arange(len(names))!=j)
    best=others[mean[others].argmin()];rng=np.random.default_rng(10921);draw=[]
    for _ in range(64):
        counts=rng.multinomial(len(matrix),np.full(len(matrix),1/len(matrix)),size=32)
        draw.append(counts@matrix/len(matrix))
    sampled=np.concatenate(draw);gain=sampled[:,others].min(1)-sampled[:,j]
    metrics={}
    for i,k in enumerate(names):
        bounds=np.quantile(sampled[:,i]-sampled[:,j],[.025,.975])
        metrics[k]=dict(pinball=float(mean[i]),coverage80=float(np.mean((pred[k][:,0]<=target)&(target<=pred[k][:,-1]))),
                        difference_relative_to_nominee=float(mean[i]-mean[j]),conditional_95=bounds.tolist())
    return dict(metrics=metrics,nominee=NOMINEE,rank=1+int(np.sum(mean<mean[j]-1e-10)),strongest=names[best],
                gain=float(mean[best]-mean[j]),conditional_95=np.quantile(gain,[.025,.975]).tolist(),observed=len(target))


def remote_model(model):
    source=model.read_text().replace('from repeat_p21_probability109 import LEVELS,boost_quantiles',
          'from sklearn.ensemble import HistGradientBoostingRegressor\nLEVELS=np.arange(1,10)/10\n'+inspect.getsource(boost_quantiles))
    source=source.replace('from repeat_p21_published_hill import kalman,transfer',inspect.getsource(transfer)+'\n'+inspect.getsource(kalman))
    source=source.replace('from repeat_p53_feedback import scales',inspect.getsource(scales))
    source+="\nimport sys,io\nwith np.load(io.BytesIO(sys.stdin.buffer.read())) as b:answer=forecast(b['early']);answer['ids']=b['ids']\ns=io.BytesIO();np.savez_compressed(s,**answer);sys.stdout.buffer.write(s.getvalue())\n"
    return source


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53'
    stage=root/'p21_population_transport_development';stage.mkdir(exist_ok=True)
    old=root/'p21_paired_5gy';prob=root/'p21_probabilistic_development';conv=root/'p21_probability109'
    protocol=repo/'docs/repeat_p21_population_transport_development.md'
    model=repo/'scripts/repeat_p21_population_transport.py'
    source=remote_model(model)
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    held=json.loads((old/'held_results.json').read_text())
    inputs=json.loads(checked(old/'issue_manifest.json',held['issue']).read_text())['files']
    historical=json.loads((prob/'results.json').read_text());traces={};entries={}
    for group in SOURCE:
        path=checked(old/(group+'_early.npz'),inputs[group+'_early.npz']);dest=stage/(group+'_issued.npz')
        with np.load(path) as b:payload=stream_packet(ids=b['ids'],early=b['early'])
        if not dest.is_file():
            for retry in range(4):
                try:raw=remote(adapter,source,'issue',payload);break
                except CalledProcessError:
                    if retry==3:raise
                    time.sleep(20*(retry+1))
            with np.load(io.BytesIO(raw)) as b:save_npz(dest,{k:b[k] for k in b.files})
        traces[group]=dict(earlier=digest(path),bank=digest(dest))
    save_json(stage/'issued.json',dict(groups=traces,model=digest(model),protocol=digest(protocol),historical=True))
    for group in SOURCE:
        out=checked(old/(group+'_outcomes.npz'),held['groups'][group]['outcome'])
        with np.load(out) as b:target=b['target'];seen=b['observed'];ids=b['ids']
        with np.load(old/(group+'_early.npz')) as b:
            np.testing.assert_equal(b['ids'],ids);z=b['early'];width=scales(z)
        with np.load(stage/(group+'_issued.npz')) as b:
            np.testing.assert_equal(b['ids'],ids);pred={n:b['forecasts'][seen,k] for k,n in enumerate(b['names'])}
            grid=b['grid'];ranks=b['ranks'][seen,b['rank_names'].tolist().index('ensemble')]
            marginal=b['marginals'][b['marginal_names'].tolist().index('published_turnover')]
            curve_choice=str(b['earlier_selected'])
        original_refs={}
        for engine in ('chronos2','chronos3'):
            original=old/'public'/(group+'_'+engine+'_p21.npz')
            checked(original,inputs[str(original.relative_to(old))]);pred[engine]=native_deciles(original,ids,'step6_quantiles')[seen]
            original_refs[engine]=digest(original)
        full=conv/'no_kinetic_features'/(group+'_early.npz')
        side=json.loads(full.with_suffix('.json').read_text());checked(full,side['output'])
        with np.load(full) as b:direct=b['receiving']
        pred['direct_prior_fluorescence_boost']=(z[:,-1,None]+width[:,None]*direct)[seen]
        s=report(pred,target[seen],width[seen]);old_metrics=historical['groups'][group]['scores']['metrics']
        s['earlier_1439_richer_inputs']=min((v['normalized_pinball'],k) for k,v in old_metrics.items())
        observed_grid=np.quantile(target[seen],grid)
        observed_ranks=(rankdata(target[seen])-.5)/sum(seen)
        # Exact terminal percentile is privileged; this diagnostic describes model error
        # and must never enter a held forecast.
        oracles={'observed_population_only':np.interp(ranks,grid,observed_grid),
                 'observed_rank_only':np.repeat(np.interp(observed_ranks,grid,marginal)[:,None],9,axis=1)}
        s['posthoc_oracle']={k:float(evaluate(q,target[seen],width[seen]).mean()) for k,q in oracles.items()}
        s['terminal_rank_error']=float(abs(ranks[:,4]-observed_ranks).mean())
        s['population_grid_mean_absolute_error_native']=float(abs(observed_grid-marginal).mean())
        s['earlier_marginal_choice']=curve_choice;s['public_originals']=original_refs
        s['issued']=len(ids);s['outcome_sha256']=digest(out);s['preparations']=1;entries[group]=s
    release=dict(groups=entries,issuance=digest(stage/'issued.json'),reviewer=digest(Path(__file__)),new_family109_targets=0)
    save_json(stage/'historical_results.json',release);save_json(repo/'results/repeat_p21_population_transport_summary.json',release)
    return {g:(s['rank'],s['gain'],s['strongest'],s['metrics'][NOMINEE],s['posthoc_oracle']) for g,s in entries.items()}


if __name__=='__main__':print(json.dumps(run(*(Path(p).resolve() for p in sys.argv[1:3])),indent=2))
