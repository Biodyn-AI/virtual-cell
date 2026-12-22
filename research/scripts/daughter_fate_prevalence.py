"""Evaluate training-only event prevalence and a diagnostic receiving-stratum oracle."""
import argparse
import gzip
import hashlib
import json
from math import fsum
from collections import Counter
from pathlib import Path
from statistics import mean


def distribution(counts):
    return [n/sum(counts) for n in counts]


def mean_distribution(vectors):
    return list(map(mean,zip(*vectors)))


def constant_brier(actual,forecast):
    # Average squared error against the observed indicators needs only the
    # marginal fraction in each class and the fixed predicted probabilities.
    by_class=[p*(1-q)**2+(1-p)*q*q for p,q in zip(actual,forecast)]
    return dict(joint=fsum(by_class),mitosis=by_class[1],g2_exit=by_class[2])


def references(donors,arm,h,clock):
    index=(2,4,6,8).index(h)
    donors={name:rows for name,rows in donors.items() if name!=arm}
    knots={}
    for name,rows in donors.items():
        counts={t:Counter() for t in (0,6,12,18)}
        for row in rows:
            counts[row['hour']][row['fates'][index]]+=1
        knots[name]={t:distribution([c[k] for k in range(4)]) for t,c in counts.items()}
    def interpolate(arms):
        lo=(clock//6)*6
        hi=min(18,lo+6)
        alpha=(clock-lo)/6
        return mean_distribution([[a*(1-alpha)+b*alpha for a,b in zip(knots[n][lo],knots[n][hi])] for n in arms])
    matched=[name for name in donors if (arm=='DMSO')==(name=='DMSO')] or list(donors)
    return {'global_donor':mean_distribution([v for time in knots.values() for v in time.values()]),
            'donor_clock':interpolate(list(donors)),'matched_treatment_class_clock':interpolate(matched)}


def calculate(donors,scores):
    out={}
    for arm,configs in scores.items():
        out[arm]={}
        for grid in ('primary','secondary'):
            tables=configs['paired_velocity'][grid]['methods']['equally_weighted']['horizons']
            rows=[]
            for horizon,t in tables.items():
                for clock,s in t['clocks'].items():
                    actual=distribution(s['counts'])
                    refs=references(donors,arm,int(horizon),int(clock))
                    refs['receiver_oracle']=actual
                    losses={name:constant_brier(actual,probs) for name,probs in refs.items()}
                    losses['blend']=dict(joint=s['multiclass_brier'],mitosis=s['mitosis']['brier'],g2_exit=s['g2_exit']['brier'])
                    rows.append(dict(clock=int(clock),horizon=int(horizon),n=s['n'],zero_exit_brier=actual[2],losses=losses))
            out[arm][grid]=rows
    return out


def load(path):
    with gzip.open(path,'rt') as file:
        return json.load(file)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('donors','scores','output'):
        cli.add_argument(name,type=Path)
    a=cli.parse_args()
    assert constant_brier([.5,.25,.25,0],[.5,.25,.25,0])['joint']==.625
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(donors_sha256=sha(a.donors),scores_sha256=sha(a.scores),
                arms=calculate(load(a.donors)['donors'],load(a.scores)['arms']))
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
