"""Decide whether the frozen abundance refinement may be evaluated on TEST100."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_crispri import dump,load
from competitive_luan_des import ANCHORS


def paired(earlier,new):
    draws=np.random.default_rng(8176432).integers(len(new['per_target']['des']),size=(5000,len(new['per_target']['des'])))
    def intervals(values):return np.quantile(values,[.025,.975]).tolist()
    def aggregate(x):
        values={k:np.asarray(x[k])[draws].mean(axis=1) for k in ('des','pds','mae')}
        parts=[(values[k]-ANCHORS[k])/(1.-ANCHORS[k]) for k in ('des','pds')]+[1.-values['mae']/ANCHORS['mae']]
        return np.maximum(0.,parts).mean(axis=0)
    info={}
    for k in ('des','pds','mae','pearson'):
        delta=np.asarray(new['per_target'][k])-earlier['per_target'][k]
        info[k]={'difference':float(delta.mean()),'ci95':intervals(delta[draws].mean(axis=1))}
    key='historical_anchor_score'
    info[key]={'difference':new['summary'][key]-earlier['summary'][key],
               'ci95':intervals(aggregate(new['per_target'])-aggregate(earlier['per_target']))}
    return info


def evaluate(receipt,oof,validation,output):
    seal=sha256(receipt.read_bytes()).hexdigest();comparison={};outcomes={}
    for key,f in [('oof',oof),('validation',validation)]:
        x=load(f)
        if x['frozen']!=seal:raise ValueError('Validation or OOF scores use a different forecast')
        reports=x['models'];comparison[key]=paired(reports['previous'],reports['abundance'])
        outcomes[key]={k:reports[k]['summary'] for k in ('previous','abundance')}
    eligible=all(s['historical_anchor_score']['difference']>0 for s in comparison.values())
    dump(output,dict(freeze_sha256=seal,physical='abundance',test_eligible=eligible,scores=outcomes,paired=comparison,
                     source_sha256={key:sha256(f.read_bytes()).hexdigest() for key,f in [('oof',oof),('validation',validation)]}))
    return eligible


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('receipt','oof','validation','output'):parser.add_argument(k,type=Path)
    a=parser.parse_args();print('TEST100 eligible',evaluate(a.receipt,a.oof,a.validation,a.output))
