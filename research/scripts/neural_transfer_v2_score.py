"""Freeze two-well forecasts and compare equal-information forecasters on held wells."""
import argparse
import json
from pathlib import Path

import numpy as np
from neural_transfer_v2 import paired_forecasts
from ucla_npc_score import digest


def align(bank, targets, genes):
    indices={g:i for i,g in enumerate(bank['genes'])}
    columns=[indices[g] for g in genes]; rows=[bank['targets'].tolist().index(t) for t in targets]
    return bank['predictions'][:,rows,:][:,:,columns],np.asarray(columns)


def pilot(bank, early, roster, output):
    targets=json.loads(roster.read_text())['new_ucla']
    with np.load(early) as data, np.load(bank) as f:
        if data['groups'].tolist()!=['REP1','REP2']:
            raise ValueError('Only the first two culture wells may enter the pilot model')
        genes=data['genes'].tolist()
        ii=[data['targets'].tolist().index(t) for t in targets]
        if not (data['n_treated'][:,ii]>=10).all() or not (data['n_controls']>=10).all():
            raise ValueError('An intervention lacks an eligible pilot well')
        prior,cols=align(f,targets,genes)
        candidates=dict(zip(f['methods'].tolist(),prior))
        candidates.update(paired_forecasts(data['observed'][:,ii,:],f['variability'][cols]))
    np.savez_compressed(output, predictions=np.stack(list(candidates.values())),methods=np.array(list(candidates)),
                        targets=np.array(targets),genes=np.array(genes))


def metrics(y,x):
    # Rows correspond to interventions. Each held group gets the same forecast matrix.
    delta=np.abs(y-x[None,:,:]).mean(axis=2)
    def directions(a):
        a=a-a.mean(axis=-1,keepdims=True)
        length=np.linalg.norm(a,axis=-1,keepdims=True)
        return np.divide(a,length,out=np.zeros_like(a),where=length>0)
    corr=directions(y)@directions(x).T
    matched=np.diagonal(corr,axis1=1,axis2=2)
    margin=matched-(corr.sum(axis=2)-matched)/(x.shape[0]-1)
    return delta,margin


def comparison(y, bank, methods, primary, targets):
    scored={name:metrics(y,x) for name,x in zip(methods,bank)}
    report={}
    idx=np.random.default_rng(271853).integers(len(targets),size=(10000,len(targets)))
    for name,(errors,margin) in scored.items():
        report[name]=dict(mae=float(errors.mean()),identity=float(margin.mean()),mae_by_target=errors.mean(0).tolist(),
                          identity_by_target=margin.mean(0).tolist(),well_mae=errors.mean(1).tolist())
    decisions={}
    for endpoint,sign in [('mae',-1),('identity',1)]:
        best=max((m for m in methods if m!=primary),key=lambda m:sign*report[m][endpoint])
        gains=sign*(np.array(report[primary][endpoint+'_by_target'])-np.array(report[best][endpoint+'_by_target']))
        decisions[endpoint]=dict(best_comparator=best,gain=float(gains.mean()),wins=int((gains>1e-12).sum()),
                                 interval=np.quantile(gains[idx].mean(axis=1),[.025,.975]).tolist())
    return dict(targets=targets,primary=primary,methods=report,paired=decisions)


def score(source,pilot_file,early,late,roster,output):
    targets=json.loads(roster.read_text())['new_ucla']
    with np.load(early) as a,np.load(late) as b,np.load(source) as f,np.load(pilot_file) as p:
        if a['groups'].tolist()!=['REP1','REP2'] or b['groups'].tolist()!=['REP3','REP4','REP5','REP6']:
            raise ValueError('Expected nonoverlapping pilot and held wells')
        for k in ('genes','targets'):
            if not np.array_equal(a[k],b[k]):
                raise ValueError('Assay axes differ between wells')
        axis=a['targets'].tolist(); all_counts=np.vstack([a['n_treated'],b['n_treated']])
        eligible=[t for t in targets if (all_counts[:,axis.index(t)]>=10).all()]
        if not (np.r_[a['n_controls'],b['n_controls']]>=10).all():
            raise ValueError('Insufficient controls')
        ii=[axis.index(t) for t in eligible]
        y=np.concatenate([a['observed'][:,ii,:],b['observed'][:,ii,:]])
        genes=a['genes'].tolist()
        no_pilot,_=align(f,eligible,genes)
        with_pilot,_=align(p,eligible,genes)
        result=dict(new_targets=eligible,excluded_low_coverage=sorted(set(targets)-set(eligible)),
                    measured_cells=all_counts[:,ii].sum(axis=1).tolist(),control_cells=np.r_[a['n_controls'],b['n_controls']].tolist(),
                    genes=len(genes),no_pilot=comparison(y,no_pilot,f['methods'].tolist(),'regulated_transfer',eligible),
                    two_well_pilot=comparison(y[2:],with_pilot,p['methods'].tolist(),'pilot_target_bin',eligible),
                    hashes={q.name:digest(q) for q in (source,early,late,pilot_file,roster)})
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='which',required=True)
    for cmd,names in [('pilot',['bank','early','roster','output']),('score',['source','pilot_file','early','late','roster','output'])]:
        part=sub.add_parser(cmd)
        for k in names: part.add_argument(k,type=Path)
    args=vars(p.parse_args()); which=args.pop('which');(pilot if which=='pilot' else score)(**args)
