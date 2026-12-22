"""Exploratory fixed-budget follow-up yield using the frozen organoid forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np

from organoid_fitness_score import patient_means


def expected_hits(score,positive,k):
    cutoff=np.partition(score,k-1)[k-1]
    better=score<cutoff
    tied=score==cutoff
    return float(positive[better].sum()+(k-better.sum())*positive[tied].mean())


def assess(folder):
    with np.load(folder/'org_inputs.npz') as data:
        panel=np.ones(len(data['genes']),bool);panel[data['panel']]=False
        hold_ids=data['patient'][data['held']]
        dev_patients=data['patient'][~data['held']]
        ref=np.median(patient_means(data['y'][:,panel],dev_patients,sorted(set(dev_patients))),axis=0)
    ids=sorted(set(hold_ids))
    y=patient_means(np.load(folder/'org_truth.npy'),hold_ids,ids)-ref
    out={}
    for arm in ('rna','pilot'):
        with np.load(folder/('org_'+arm+'.npz')) as b:
            results={}
            for name,pred in zip(b['methods'],b['predictions']):
                p=patient_means(pred,hold_ids,ids)-ref
                counts=[]
                for truth,predicted in zip(y,p):
                    ok=np.isfinite(truth)
                    selected=truth[ok]<=np.quantile(truth[ok],.10)
                    counts.append(expected_hits(predicted[ok],selected,96))
                results[name]={'average_hits_per_96':float(np.mean(counts)),'patients':counts}
        primary=results['variance_adaptive_stack']
        rivals=[v for k,v in results.items() if k!='variance_adaptive_stack']
        weights=np.random.default_rng(211).multinomial(len(ids),[1/len(ids)]*len(ids),4000)/len(ids)
        gain=weights@np.asarray(primary['patients'])-np.max(weights@np.asarray([v['patients'] for v in rivals]).T,axis=1)
        out[arm]={'methods':results,'best_alternative':max((n for n in results if n!='variance_adaptive_stack'),key=lambda n:results[n]['average_hits_per_96']),
                  'gain_vs_best_95':np.quantile(gain,[.025,.975]).tolist()}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    (a.folder/'org_followup.json').write_text(json.dumps(assess(a.folder),indent=2)+'\n')
