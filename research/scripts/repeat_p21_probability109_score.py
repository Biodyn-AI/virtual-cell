"""Decode the registered hour after the signed two-laboratory release, and score all rivals."""
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_probability109 import LEVELS
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_p21_paired_radiation_source import darmstadt,select_cells
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

ALPHA=.05/(109*110)


def resample_losses(errors,names,draws):
    n=len(errors);idx=names.index('mixture');others=np.flatnonzero(np.arange(len(names))!=idx)
    ordinary=others[others!=names.index('whole_kinetic_feature_removal')]
    mean=errors.mean(axis=0);rng=np.random.default_rng(1092026)
    boot=[];extreme=(draws>=100000)
    sets={'registered':ordinary,'expanded':others}
    margins={k:[] for k in sets} if extreme else {}
    for start in range(0,draws,48):
        counts=rng.multinomial(n,np.full(n,1/n),size=min(48,draws-start))
        losses=counts@errors/n
        if extreme:
            for k,inds in sets.items():margins[k].extend((losses[:,inds].min(1)-losses[:,idx]).tolist())
        else:boot.append(losses)
    if extreme:
        return {k:dict(family_lower=float(np.quantile(v,ALPHA)),at_or_below_zero=int(np.sum(np.asarray(v)<=0)),
                       draws=draws,tail_mass=ALPHA) for k,v in margins.items()}
    projected=np.concatenate(boot)
    quant=lambda x:np.quantile(x,[.025,.975],axis=0).tolist()
    result={}
    for k,index in sets.items():
        best=index[mean[index].argmin()]
        result[k]=dict(strongest=names[best],rank=1+int(np.sum(mean[index]<mean[idx]-1e-12)),
            candidate=float(mean[idx]),best=float(mean[best]),gain=float(mean[best]-mean[idx]),
            cell_95=quant(projected[:,index].min(1)-projected[:,idx]),methods=len(index)+1)
    result['ablations']={name:dict(gain=float(mean[i]-mean[idx]),cell_95=quant(projected[:,i]-projected[:,idx]))
        for i,name in enumerate(names) if name in ('mixture_without_kinetics','mixture_constant_forcing','whole_kinetic_feature_removal')}
    result['per_method_cell_95']=dict(zip(names,np.asarray(quant(projected)).T.tolist()))
    return result


def summarize(target,last,scale,q,names,draws=4096,fields=None):
    if not len(target) or not np.isfinite(target).all() or not (scale>0).all():raise ValueError('No valid subset')
    native=(target-last)/scale;error=native[:,None,None]-q
    loss=np.maximum(LEVELS*error,(LEVELS-1)*error).mean(2)
    if draws>=100000:return resample_losses(loss,names,draws)
    report=resample_losses(loss,names,draws);interval=report.pop('per_method_cell_95')
    metrics={}
    for j,name in enumerate(names):
        z=q[:,j,:];width=z[:,-1]-z[:,0]
        # Averages of these nine losses reproduce the registered score. Strict
        # tail misses leave an observation equal to either interval endpoint inside.
        decile=np.maximum(LEVELS*error[:,j],(LEVELS-1)*error[:,j]).mean(0)
        metrics[name]=dict(raw_pinball=float((loss[:,j]*scale).mean()),normalized_pinball=float(loss[:,j].mean()),
            cell_95=interval[name],coverage80=float(((native>=z[:,0])&(native<=z[:,-1])).mean()),
            normalized_decile_pinball=decile.tolist(),below_interval80=float((native<z[:,0]).mean()),
            above_interval80=float((native>z[:,-1]).mean()),
            normalized_width80=float(width.mean()),width80=float(np.mean(width*scale)),
            fraction_at_or_below=(native[:,None]<=z).mean(0).tolist())
    report.update(metrics=metrics,observed=len(target),cell_draws=draws,preparations=1,between_preparation_95=None)
    if fields is not None:
        unique=np.unique(fields[fields!=''])
        if len(unique)>1:
            field_losses=np.stack([loss[fields==g].mean(0) for g in unique])
            field_metrics=resample_losses(field_losses,names,draws)
            # Outcomes are averaged within documented fields and fields have equal weight.
            report['field_subset']=dict(fields=len(unique),names=unique.tolist(),cells=int((fields!='').sum()),
                field_counts={str(g):int(sum(fields==g)) for g in unique},registered=field_metrics['registered'],
                expanded=field_metrics['expanded'],ablations=field_metrics['ablations'],unit='field within one preparation')
    return report


def run(studies,backup,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109';extra=stage/'no_kinetic_features'
    proof=json.loads((stage/'issue_restore.json').read_text());signed=Path(proof['snapshot'])/'data'
    main=json.loads(checked(stage/'issued.json',proof['registered']).read_text());more=json.loads(checked(extra/'issued.json',proof['supplement']).read_text())
    if (digest(signed/'family109/issued.json'),digest(signed/'family109/no_kinetic_features/issued.json'))!=(proof['registered'],proof['supplement']):
        raise ValueError('Both issued archives must be independently restored')
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    verify_signed_receipt(signed.parent,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    worker="import io,sys,json\nimport numpy as np\nLEVELS=np.arange(1,10)/10\nALPHA=.05/(109*110)\n"
    worker+=inspect.getsource(resample_losses)+'\n'+inspect.getsource(summarize)
    worker+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    out=summarize(b['truth'],b['last'],b['scale'],b['q'],b['names'].tolist(),int(b['draws']),fields=b['fields'])
print(json.dumps(out,allow_nan=False))
"""
    earlier=json.loads((stage/'public_inputs.json').read_text());all_scores={};packets={}
    for group in GROUPS:
        ep=checked(root/'p21_probability_new_sources'/(group+'_early.npz'),earlier['groups'][group]['source'])
        with np.load(ep) as b:ids=b['ids'];indices=b['source_rows']
        if group.startswith('harvard'):
            native=root/'sources_followup/feedforward/traces_Texas.csv'
            checked(native,earlier['groups'][group]['source_context']['source'])
            with native.open(encoding='utf-8-sig') as file:truth=select_cells(file,indices,[87])[:,0]
            seen=np.isfinite(truth)&(truth!=-1)
        else:
            identifier='p21_p21wt' if group=='darmstadt_wt' else 'p21_p21PIPmut'
            _,signal=darmstadt(root,'Sheng et al Figure 3K.zip',np.array([22]),[identifier])
            truth=signal[identifier][indices,0];seen=np.isfinite(truth)
        out=stage/'outcomes'/(group+'.npz');save_npz(out,dict(ids=ids,target=np.where(seen,truth,np.nan),observed=seen))
        all_scores[group]={}
        for cohort in ('matched','full'):
            key=group+'_'+cohort+'.npz';qpath=checked(stage/'issued'/key,main['files']['issued/'+key])
            control=checked(extra/key,more['files'][key])
            with np.load(qpath) as b,np.load(control) as c:
                names=b['names'].tolist()+['whole_kinetic_feature_removal'];np.testing.assert_equal(b['ids'],c['ids'])
                lookup={v:i for i,v in enumerate(ids)};rows=np.asarray([lookup[v] for v in b['ids']])
                valid=seen[rows];rows=rows[valid];target=truth[rows]
                q=np.concatenate([b['normalized'][valid],c['normalized'][valid,None,:]],axis=1)
                last=b['last'][valid];scale=b['scale'][valid]
                fields=np.full(len(rows),'')
                if group=='harvard_10':
                    with np.load(checked(extra/'harvard_10_fields.npz',more['files']['harvard_10_fields.npz'])) as f:
                        np.testing.assert_equal(ids,f['ids']);fields=f['fields'][rows]
                values=dict(truth=target,last=last,scale=scale,q=q,names=np.array(names),fields=fields)
                if group in GROUPS[:2] and cohort=='matched':packets[group]=values
            s=json.loads(remote(adapter,worker,'score',stream_packet(**values,draws=4096)))
            s.update(issued=len(valid),observable_fraction=float(valid.mean()),outcome=digest(out),forecast=digest(qpath),control=digest(control))
            all_scores[group][cohort]=s
    primary=[all_scores[g]['matched']['registered']['gain'] for g in GROUPS[:2]]
    stringent={}
    if min(primary)>1e-12:
        for g in GROUPS[:2]:
            stringent[g]=json.loads(remote(adapter,worker,'score',stream_packet(**packets[g],draws=1000000)))
    save_json(stage/'results.json',dict(issue=digest(stage/'issue_restore.json'),groups=all_scores,allocation=ALPHA,
        stringent_cell_only=stringent,independent_preparations_per_condition=1))
    independent={};summary={}
    for g,cohorts in all_scores.items():
        summary[g]={};independent[g]={}
        for c,record in cohorts.items():
            key=g+'_'+c+'.npz'
            with np.load(stage/'outcomes'/(g+'.npz')) as t,np.load(stage/'issued'/key) as b,np.load(extra/key) as add:
                lookup=dict(zip(t['ids'],t['target']));target=np.array([lookup[k] for k in b['ids']])
                valid=np.isfinite(target);y=target[valid,None];width=b['scale'][valid,None];last=b['last'][valid,None]
                q=np.concatenate([b['normalized'][valid],add['normalized'][valid,None,:]],axis=1)
                names=b['names'].tolist()+['whole_kinetic_feature_removal'];worst=0.
                for j,name in enumerate(names):
                    curve=last+width*q[:,j];delta=y-curve
                    loss=(abs(delta)/2+(LEVELS-.5)*delta).mean(1)
                    actual=[loss.mean(),(loss/width[:,0]).mean()]
                    expected=[record['metrics'][name][k] for k in ('raw_pinball','normalized_pinball')]
                    worst=max(worst,float(np.max(abs(np.asarray(actual)-expected))))
                if worst>1e-8:raise ValueError('Cold scientific score differs')
                independent[g][c]=dict(methods=len(names),maximum_absolute_difference=worst)
            summary[g][c]={k:record[k] for k in ('registered','expanded','ablations','issued','observed','preparations','between_preparation_95')}
            summary[g][c]['nominee_calibration']=record['metrics']['mixture']
            if 'field_subset' in record:summary[g][c]['field_subset']=record['field_subset']
    save_json(stage/'independent_metrics.json',independent)
    save_json(repo/'results/repeat_p21_probability109_summary.json',
              dict(groups=summary,allocation=ALPHA,conditional_adjusted=stringent,full_results=digest(stage/'results.json')))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
