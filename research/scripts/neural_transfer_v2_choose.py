"""Score externally frozen neural RNA signatures against independent CHOOSE organoids."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from neural_transfer_v2 import paired_forecasts
from neural_transfer_v2_h9 import pilot_law,column_index
from neural_transfer_v2_score import comparison,metrics
from ucla_npc_score import digest


def natural_key(label):
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)',label)]


def combine(group,size,means,batches,targets,reference):
    """Form treated-minus-local-control contrasts before combining anatomical lineages."""
    lookup={row:index for index,row in enumerate(group)}
    if len(lookup)!=len(group):raise ValueError('Stratum labels must be unique')
    values=np.zeros((len(batches),len(targets),means.shape[-1]))
    counts=np.zeros(values.shape[:2],dtype=int)
    for i,(batch,lineage,target,status) in enumerate(group):
        if status!='on' or target not in targets:continue
        control=(batch,lineage,'NT','on') if reference=='NT' else (batch,lineage,target,'off')
        j=lookup.get(control)
        if j is None or size[j]<10:continue
        b,t=batches.index(batch),targets.index(target)
        values[b,t]+=(means[i]-means[j])*size[i];counts[b,t]+=size[i]
    np.divide(values,counts[:,:,None],out=values,where=counts[:,:,None]>0)
    return values,counts


def merge(effects,counts,mask):
    n=counts[mask].sum(0)
    mean=(effects[mask]*counts[mask,:,None]).sum(0)
    np.divide(mean,n[:,None],out=mean,where=n[:,None]>0)
    return mean,n


def assess(bank,groups,counts,means,batches,targets,genes,reference,details):
    effect,n=combine(groups,counts,means,batches,targets,reference)
    coverage=(n>0).sum(0)
    response,cells=merge(effect,n,np.ones(len(batches),dtype=bool))
    chosen=np.flatnonzero((cells>=20)&(coverage>=2))
    names=bank['methods'].tolist()
    ti=column_index(bank['targets'],targets);gi=column_index(bank['genes'],genes)
    x=bank['predictions'][:,ti][:,:,gi]
    report={'target_axis':targets,'library_axis':batches,'cells_per_library':n.tolist(),
            'eligible':[targets[i] for i in chosen]}
    if len(chosen)>=2:
        report['primary']=comparison(response[None,chosen],x[:,chosen],names,'historical_multistudy',report['eligible'])
    if not details:return report
    ids=[i for i in chosen if targets[i] in bank['prior_targets']]
    if len(ids)>1:
        oldti=column_index(bank['prior_targets'],[targets[i] for i in ids])
        old=bank['prior_predictions'][:,oldti][:,:,gi]
        report['hon_matched']=comparison(response[None,ids],np.concatenate([x[:,ids],old]),
                                          names+['hon_'+a for a in bank['prior_methods'].tolist()],
                                          'historical_multistudy',[targets[i] for i in ids])
    ranks=np.arange(len(batches));halves=[merge(effect,n,ranks%2==i) for i in range(2)]
    ok=(halves[0][1]>=10)&(halves[1][1]>=10)
    if ok.sum()>=3:
        a,b=halves[0][0][ok],halves[1][0][ok]
        m=[metrics(a[None],b),metrics(b[None],a)]
        report['interleaved_agreement']=dict(targets=np.array(targets)[ok].tolist(),
                                             mae=float(np.mean([s[0].mean() for s in m])),
                                             identity=float(np.mean([s[1].mean() for s in m])))
    folds=[merge(effect,n,ranks%4==i) for i in range(4)]
    sel=np.flatnonzero((np.stack([s[1] for s in folds])>=10).all(0))
    report['paired_pilot_targets']=[targets[i] for i in sel]
    if len(sel)>=5:
        p=np.stack([s[0][sel] for s in folds]);v=bank['variability'][gi]
        methods=paired_forecasts(p[:2],v)
        methods['historical_pilot']=pilot_law(p[:2],v,bank['pilot_parameters'])
        report['paired_pilot']=comparison(p[2:],np.concatenate([x[:,sel],np.stack(list(methods.values()))]),
                                          names+list(methods),'historical_pilot',[targets[i] for i in sel])
    return report


def score(directory,bank_path,seal_path,output):
    seal=json.loads(seal_path.read_text())['sha256']
    if digest(bank_path)!=seal['h9-forecasts.npz']:raise ValueError('Bank checksum differs')
    with np.load(directory/'choose-observed.npz') as obs,np.load(bank_path) as bank:
        groups=list(zip(*(obs[f].tolist() for f in ('batch','lineage','target','status'))))
        size=obs['size'];means=obs['means'];genes=obs['genes'].tolist();targets=obs['queries'].tolist()
        batches=sorted({r[0] for r in groups},key=natural_key)
        if np.any(size<=0) or not np.isfinite(means).all():raise ValueError('Invalid observed strata')
        report={'genes':len(genes),'registered_forecasts_sha256':digest(bank_path),
                'observed_sha256':digest(directory/'choose-observed.npz')}
        for ref in ('NT','same_target_off'):
            report[ref]=assess(bank,groups,size,means,batches,targets,genes,ref,True)
            for lineage in sorted({r[1] for r in groups}):
                sel=[i for i,r in enumerate(groups) if r[1]==lineage]
                report[ref+'_'+lineage]=assess(bank,[groups[i] for i in sel],size[sel],means[sel],batches,
                                                targets,genes,ref,False)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('directory','bank_path','seal_path','output'):p.add_argument(arg,type=Path)
    score(**vars(p.parse_args()))
