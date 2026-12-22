"""Combine independently frozen RNA and two-pilot forecasts before organoid drug scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_pharmacotyping import PILOTS, TARGETS, calibrate, forecast_bank, ranks, source_table


def mixture_weights(pilot,rna,observed):
    # Equal weight per drug avoids favoring the drug with the fewest missing data.
    gap=rna-pilot
    ok=np.isfinite(observed)&np.isfinite(gap)
    if np.any(ok.sum(0)==0):raise ValueError('Each drug requires historical outcomes')
    cross=np.sum(np.where(ok,gap*(observed-pilot),0),axis=0)/ok.sum(0)
    gram=np.sum(np.where(ok,gap**2,0),axis=0)/ok.sum(0)
    common=float(np.clip(cross.sum()/max(gram.sum(),1e-12),0,1))
    by_drug=np.clip(cross/np.maximum(gram,1e-12),0,1)
    return common,by_drug


def pilot_oof_table(training):
    # Choose the penalty anew inside every outer fold to keep each validation
    # patient's outcomes out of the model used for that patient's forecast.
    order=sorted(training.index,key=lambda p:hashlib.sha256(('pdac-5-drugs:'+str(p)).encode()).hexdigest())
    which={v:i%5 for i,v in enumerate(order)}
    oof=pd.DataFrame(index=training.index,columns=TARGETS,dtype=float)
    for i in range(5):
        val=[which[p]==i for p in training.index]
        test=training.loc[val];train=training.loc[np.logical_not(val)]
        penalty,_=calibrate(train)
        bank=forecast_bank(ranks(train[PILOTS]),ranks(train[TARGETS]),ranks(test[PILOTS]),penalty)
        oof.loc[test.index]=bank['pooled_drug_ridge']
    return oof


def weighted(pilot,rna,w):
    return pilot+(rna-pilot)*w


def join(source,folder,rna_file):
    # The standardized bridge contains resistance-aligned predictions without
    # Shanghai outcome values. All score columns remain in the independent evaluator.
    with np.load(rna_file) as r:
        ids,targets=r['ids'].astype(str),r['drugs'].astype(str)
        alternatives=dict(zip(r['methods'],r['forecasts']))
        # This source-only method has an exactly matched out-of-fold RNA predictor.
        # The published lists and registered blend are available as separate competitors.
        forecast=alternatives['rederived_blend']
        train_ids=r['source_ids'].astype(str)
        historical=r['oof'][r['oof_methods'].tolist().index('rederived_blend')]
        source_response=r['source_auc']
    if len(set(ids))!=len(ids) or len(set(train_ids))!=len(train_ids):
        raise ValueError('A cohort must have unique donor or sample identifiers')
    def axis(ind,choose):
        loc={e:i for i,e in enumerate(ind)}
        return [loc[n] for n in choose]
    chosen=['5-FU','Oxaliplatin']
    rr=axis(targets,chosen)
    with np.load(folder/'shanghai_forecast.npz') as p:
        recipients=[n for n in p['ids'] if n in ids]
        if len(recipients)<10:raise ValueError('Insufficient joint RNA and pilot coverage')
        pp=axis(p['targets'],chosen);ii=axis(p['ids'],recipients)
        pilots={n:v[ii][:,pp] for n,v in zip(p['methods'],p['forecasts'])}
    ir=axis(ids,recipients)
    rn=forecast[ir][:,rr]
    training=source_table(source)
    oo=pilot_oof_table(training)
    oo.index=oo.index.astype(str)
    training.index=training.index.astype(str)
    common=[n for n in train_ids if n in oo.index]
    if len(common)<10:raise ValueError('Too few joint historical patients')
    rows=axis(train_ids,common)
    historical=historical[rows][:,rr]
    shared,per=mixture_weights(oo.loc[common,chosen].to_numpy(),historical,ranks(source_response[rows][:,rr]))
    pilot=pilots['pooled_drug_ridge']
    bank={**{'pilot_'+k:v for k,v in pilots.items()},'rna':rn}
    bank.update({'rna_'+k:v[ir][:,rr] for k,v in alternatives.items()})
    for n,v in pilots.items():
        bank['half_'+n]=weighted(v,rn,.5)
        bank['published_half_'+n]=weighted(v,alternatives['registered_blend'][ir][:,rr],.5)
    for weight in (.25,.75):bank['rna_weight_'+str(weight)]=weighted(pilot,rn,weight)
    bank['shared_weight']=weighted(pilot,rn,shared)
    bank['drug_weights']=weighted(pilot,rn,per)
    path=folder/'shanghai_joint.npz'
    if not all(np.isfinite(v).all() for v in bank.values()):raise ValueError('A frozen joint prediction is nonfinite')
    np.savez_compressed(path,methods=np.array(list(bank)),forecasts=np.stack(list(bank.values())),ids=np.array(recipients),targets=np.array(chosen))
    record=dict(rna_sha256=hashlib.sha256(rna_file.read_bytes()).hexdigest(),joint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                training=common,recipients=recipients,shared_weight=shared,drug_weights=per.tolist(),targets=chosen)
    (folder/'shanghai_joint_seal.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','folder','rna_file'):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    join(args.source,args.folder,args.rna_file)
