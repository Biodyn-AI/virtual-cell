"""Freeze H1 out-of-fold, validation, and test forecasts under one abundance-specific rendering."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

from competitive_arc_reference_kolf import add_donors,measured
from competitive_arc_reference_tail import candidates
from competitive_crispri import dump,load
from competitive_de_rank import abundance_bins,model,split_names
from competitive_de_rank_joint import physical
from competitive_luan import index


def freeze(raw,subsets,trainfile,centered,tailfile,joint,bank,receipt):
    law=load(joint)['physical']
    if law!='signed25':raise ValueError('Unexpected prior joint forecast')
    reg=load(raw/'axis.json.gz');genes=reg['genes'];all_names=reg['targets']
    names={k:split_names(raw,v) for k,v in [('oof','Training'),('validation','Validation'),('test','Test')]}
    sources=add_donors(raw,subsets,all_names,genes)
    with np.load(trainfile) as tr,np.load(centered) as c,np.load(tailfile) as tail:
        training=names['oof'];ii=index(tr['targets'],training);gi=index(tr['genes'],genes)
        fc=np.log2(tr['fc'][np.ix_(ii,gi)].astype(float));pvalues=tr['p'][np.ix_(ii,gi)]
        trctrl=tr['control'][gi].astype(float);ctrl=c['control'][index(c['genes'],genes)]
        train_y,_=measured(raw/'official_train_means.npz','train',training,genes)
        rule=tail['rule'].item();fold_order=sorted(range(len(training)),key=lambda i:sha256(('h1-de-rank-oof-v1/'+training[i]).encode()).digest())
        result=dict(genes=np.asarray(genes),control=ctrl)
        matrix=sources['nour'].astype(float).copy();pos={g:i for i,g in enumerate(genes)}
        for i,t in enumerate(all_names):
            if t in pos:matrix[i,pos[t]]=np.nan
        fold_ids={}
        for s,targets in names.items():
            result[s+'_targets']=np.asarray(targets)
            forecasts={k:np.empty((len(targets),len(genes)),np.float32) for k in ('previous','abundance')}
            folds=[(np.array(sorted(set(range(150))-set(fold_order[f::5]))),np.array(sorted(fold_order[f::5]))) for f in range(5)] if s=='oof' else [(np.arange(150),np.arange(len(targets)))]
            for f,(learn,held) in enumerate(folds):
                trnames=[training[i] for i in learn];heldnames=[targets[i] for i in held]
                if s=='oof':
                    fold_ids[str(f)]=heldnames
                    _,delta=next(candidates(sources,all_names,genes,trnames,train_y[learn],heldnames,ctrl,[rule]))
                    identity=np.maximum(0.,ctrl+delta)
                else:
                    ix=np.ix_(index(c[s+'_targets'],heldnames),index(c['genes'],genes))
                    identity=c[s+'_centered'][ix]
                # FDR is a panel statistic. Re-estimate it inside the fit partition so the held
                # interventions cannot affect the labels assigned to any fitted gene.
                subset_p=pvalues[learn]
                fitted_calls=false_discovery_control(subset_p.ravel()).reshape(subset_p.shape)<.05
                _,fits=model(matrix,index(all_names,trnames),index(all_names,heldnames),fc[learn],fitted_calls,trctrl,abundance=True)
                for key,method in [('previous','kernel'),('abundance','kernel_abundance')]:
                    forecasts[key][held]=physical(ctrl,identity,fits[method])[law]
            for k,v in forecasts.items():result[s+'_mean_'+k]=v
    np.savez_compressed(bank,**result)
    strata=abundance_bins(trctrl)
    stats={str(i):dict(genes=int(np.sum(strata==i)),mean_abs_logfc=float(np.abs(fc[:,strata==i]).mean()),
                       q99_abs_logfc=float(np.quantile(np.abs(fc[:,strata==i]),.99))) for i in np.unique(strata)}
    dump(receipt,dict(methods=['previous','abundance'],selection_endpoint='historical_anchor_score',folds=fold_ids,
                      direct_prior=law,tail_prior=rule,training_abundance=stats,
                      plan_sha256=sha256((Path(__file__).resolve().parents[1]/'docs/competitive_de_rank_abundance_plan.md').read_bytes()).hexdigest(),
                      arrays={k:sha256(v.tobytes()).hexdigest() for k,v in result.items()}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','subsets','train','centered','tail','joint','bank','receipt'):cli.add_argument(k,type=Path)
    a=cli.parse_args();freeze(a.raw,a.subsets,a.train,a.centered,a.tail,a.joint,a.bank,a.receipt)
