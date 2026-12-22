"""Compare a development-selected rare-dependency head with equal-budget probability and effect rankings."""
import argparse
import json
from pathlib import Path
import numpy as np
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_rare_head import STUDY,PRIMARY,SECOND
from pancrispr_selective import hit_rates


def gain(rates,rivals,weights):
    p=np.asarray(rates)
    alternatives=np.stack(rivals)
    delta=p@weights.T-(alternatives@weights.T).max(0)
    return dict(gain=float(p.mean()-alternatives.mean(1).max()),ci95=np.quantile(delta,[.025,.975]).tolist())


def probability_metrics(p,y):
    observed=np.isfinite(y)
    if not np.isfinite(p[observed]).all() or np.any((p[observed]<0)|(p[observed]>1)):
        raise ValueError('Risk must be finite and between zero and one')
    p=np.where(observed,p,np.nan).astype(float)
    labels=np.where(observed,y<-.5,np.nan)
    eps=np.clip(p,1e-7,1-1e-7)
    brier=np.nanmean((p-labels)**2,axis=1)
    loss=np.nanmean(-labels*np.log(eps)-(1-labels)*np.log1p(-eps),axis=1)
    return dict(brier=float(brier.mean()),donor_brier=brier.tolist(),log_loss=float(loss.mean()),donor_log_loss=loss.tolist(),
                predicted_risk=float(np.nanmean(p,axis=1).mean()),measured_risk=float(np.nanmean(labels,axis=1).mean()))


def score(root,cohort,primary_only=False):
    a=root/'analyses'
    study=a/STUDY
    folder=a/cohort
    lock=json.loads((study/'forecast_seal.json').read_text())
    model=lock['selected']
    if cohort in (PRIMARY,SECOND):
        prefix='primary' if cohort==PRIMARY else 'second'
        expected=lock['outputs'][prefix]
        reference=folder/'global_forecasts.npz'
        reference_hash=json.loads((folder/'global_seal.json').read_text())['forecast_sha256']
    else:
        prefix=cohort
        fresh=json.loads((study/(prefix+'.json')).read_text())
        expected=fresh['forecast_sha256']
        if fresh['model_sha256']!=lock['model_sha256']:
            raise ValueError('Additional model differs')
        joint=json.loads((folder/'joint_seal.json').read_text())
        if joint['rare_sha256']!=expected or digest(folder/'joint_seal.json')!=json.loads((folder/'held_receipt.json').read_text())['joint_sha256']:
            raise ValueError('Joint cohort seal changed')
        reference=root/joint['sources'][0]
        reference_hash=joint['magnitude_sha256']
    new_file=study/(prefix+'.npz')
    held=folder/'held.npz'
    if digest(new_file)!=expected or digest(reference)!=reference_hash:
        raise ValueError('Forecast matrices changed')
    if digest(held)!=json.loads((folder/'held_receipt.json').read_text())['sha256']:
        raise ValueError('Held outcomes changed')
    with np.load(held) as measured,np.load(reference) as old,np.load(new_file) as new:
        ids=old['ids']
        genes=old['genes'][np.isin(old['genes'],new['genes'])]
        np.testing.assert_array_equal(ids,measured['ids'])
        np.testing.assert_array_equal(ids,new['ids'])
        y=measured['observed'][:,axis_map(measured['genes'],genes)]
        use=axis_map(new['genes'],genes)
        olduse=axis_map(old['genes'],genes)
        keep=new['primary'] if primary_only else np.ones(len(ids),dtype=bool)
        ids=ids[keep]
        y=y[keep]
        prevalence=new['prevalence'][use]
        sd=new['sd'][np.ix_(keep,use)]
        neffects=new['probability']
        effects=old['forecasts']
        methods={}
        calibration={}
        for cutoff in (.1,.25,.5):
            eligible=prevalence<=cutoff
            rates={}
            for name,p in zip(new['methods'],neffects):
                individual=p[np.ix_(keep,use)]
                rates['head/'+name]=hit_rates(-individual,y,eligible)
                if cutoff==.1 and name!='continuous_ridge':
                    calibration[name]=probability_metrics(individual[:,eligible],y[:,eligible])
            for name,p in zip(old['methods'],effects):
                if name.startswith('symmetric_replayed_project'):
                    continue
                v=p[np.ix_(keep,olduse)]
                rates['effect/'+name]=hit_rates(v,y,eligible)
                rates['scaled/'+name]=hit_rates((v+.5)/sd,y,eligible)
            rates['historic_frequency']=hit_rates(np.broadcast_to(-prevalence,y.shape),y,eligible)
            target='head/'+model
            rivals=[n for n in rates if n!=target]
            ranked=sorted(rates,key=lambda n:-rates[n].mean())
            n=len(ids)
            draws=np.random.default_rng(81572).integers(0,n,(10000,n))
            weights=np.column_stack([(draws==i).sum(1)/n for i in range(n)])
            groups={'all':rivals,'old_continuous':[k for k in rivals if k.startswith('effect/')],
                    'scaled_effects':[k for k in rivals if k.startswith('scaled/')],'other_rare_heads':[k for k in rivals if k.startswith('head/')],
                    'static_eb':['head/empirical_bayes'],'published_forests':[k for k in rivals if any(term in k for term in ('goloco','refit_published','symmetric_authored','symmetric_modern_RF'))]}
            compared={}
            for group,names in groups.items():
                best=max(names,key=lambda k:rates[k].mean())
                compared[group]=dict(best=best,precision=float(rates[best].mean()),donor_wins=int((rates[target]>rates[best]).sum()),
                    strongest_reselected=gain(rates[target],[rates[k] for k in names],weights))
            methods[str(cutoff)]=dict(eligible=int(eligible.sum()),ranking=ranked,model_rank=1+int(sum(rates[k].mean()>rates[target].mean() for k in rivals)),
                precision=float(rates[target].mean()),comparisons=compared,per_donor={k:v.tolist() for k,v in rates.items()})
    static=calibration['empirical_bayes']
    calibration_gains={name:gain(-np.array(calibration[model][key]),[-np.array(static[key])],weights)
                       for name,key in [('brier','donor_brier'),('log_loss','donor_log_loss')]}
    out=dict(selected=model,ids=ids.tolist(),genes=len(genes),new_sha256=expected,reference_sha256=digest(reference),held_sha256=digest(held),
             panels=methods,calibration=calibration,calibration_vs_static=calibration_gains)
    suffix='_primary_scores.json' if primary_only else '_scores.json'
    (study/(prefix+suffix)).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cohort')
    parser.add_argument('--primary-only',action='store_true')
    args=parser.parse_args()
    score(args.root,args.cohort,args.primary_only)
