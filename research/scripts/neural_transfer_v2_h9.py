"""Train cross-study matched-signature transfer and paired-pilot denoising on earlier assays."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from ding_rg_forecasts import project
from neural_transfer_v2 import lad_gain, reliability_weights
from ucla_npc_score import digest


def source_terms(studies, target, kolf, regulatory):
    # The common component can carry a shared control-well shift. Use target-specific
    # departures from it when constructing the reproducibility terms.
    raw, stable = [], []
    for roster, x in studies.values():
        if target not in roster:
            continue
        t=roster.index(target)
        raw.append(x[:,t].mean(0))
        specific=x[:,t] - x.mean(1)
        first,second=specific[::2].mean(0),specific[1::2].mean(0)
        stable.append(np.where(first*second>0,np.sign(first)*np.minimum(abs(first),abs(second)),0.))
    if not raw:
        flat=np.zeros_like(kolf)
        return np.stack([flat,flat,flat,regulatory])
    raw_mean,latent=np.mean(raw,axis=0),np.mean(stable,axis=0)
    return np.stack([raw_mean,latent,np.where(kolf*latent>0,latent,0.),regulatory])


def pilot_parts(pilots, variability):
    a,b=np.array(pilots,float)
    ca,cb=a.mean(0),b.mean(0)
    center=(ca+cb)/2
    c=float(reliability_weights(np.array([ca@cb]),np.array([center@center]))[0])*center
    a,b=a-ca,b-cb
    mean=(a+b)/2
    cross,power=a*b,mean**2
    global_=reliability_weights(cross.sum(1),power.sum(1))[:,None]*mean
    binned=np.zeros_like(mean)
    for indices in np.array_split(np.argsort(variability,kind='stable'),min(len(variability),8)):
        x=cross[:,indices].sum(1);p=power[:,indices].sum(1)
        other_x=(x.sum()-x)/max(1,len(x)-1);other_p=(p.sum()-p)/max(1,len(p)-1)
        binned[:,indices]=mean[:,indices]*reliability_weights(x+other_x,p+other_p)[:,None]
    return c,global_,binned


def pilot_law(pilots,variability,weights):
    c,g,b=pilot_parts(pilots,variability)
    common,specific,mix=weights
    return common*c+specific*((1-mix)*g+mix*b)


def train_pilot(studies,variability):
    grid=list(product((0.,.25,.5,1.),(.25,.5,.75,1.),(0.,.25,.5,1.)))
    totals=np.zeros(len(grid))
    for name in ('hon','ucla'):
        x=studies[name][1]
        c,g,b=pilot_parts(x[:2],variability)
        # Score source forecasts on each later library separately, normalized to
        # that study's zero error so different assay scales receive equal weight.
        for i,(k,s,m) in enumerate(grid):
            f=k*c+s*((1-m)*g+m*b)
            totals[i]+=float(np.mean([np.mean(np.abs(v-f)) for v in x[2:]])/np.abs(x[2:]).mean())
    best=int(np.argmin(totals))
    return grid[best],float(totals[best]/2)


def column_index(source, target):
    lookup={g:i for i,g in enumerate(source)}
    return [lookup[v] for v in target]


def freeze(archive, root, roster, output):
    a=archive/'neural-transfer-v2'
    hon=archive/'2026-11-30-wtc-recurrence/derived'
    early,late=[np.load(a/f'{k}.npz') for k in ('early','late')]
    ding=np.load(root/'ding_rg_observed.npz')
    core=np.load(a/'all-methods.npz')
    with early,late,ding,core,np.load(hon/'panel.npz') as p:
        shared=set(early['genes']).intersection(ding['genes'])
        genes=[g for g in core['genes'].tolist() if g in shared]
        # Map once, then materialize only the common measured axes.
        cols=column_index(core['genes'],genes);hcols=column_index(p['genes'],genes)
        ucols=column_index(early['genes'],genes);dcols=column_index(ding['genes'],genes)
        if not np.array_equal(early['targets'],late['targets']) or not np.array_equal(early['genes'],late['genes']):
            raise ValueError('Historical RNA axes changed')
        usable=np.min(ding['n_treated'],axis=0)>=10
        studies={'hon':(p['targets'].tolist(),p['npc'][:,:,hcols].astype(float)),
                 'ucla':(early['targets'].tolist(),np.concatenate([early['observed'][:,:,ucols],late['observed'][:,:,ucols]])),
                 'ding':(ding['targets'][usable].tolist(),ding['observed'][:,usable][:,:,dcols])}
        targets=core['targets'].tolist()
        original=core['predictions'][:,:,cols]; methods=core['methods'].tolist()
        raw=original[methods.index('raw_kolf')]; prior=original[methods.index('regulated_transfer')]
        cal_x,cal_y,units=[],[],[]
        for lab,(labels,response) in studies.items():
            outside={n:v for n,v in studies.items() if n!=lab}
            for t,target in enumerate(labels):
                if not any(target in source[0] for source in outside.values()):
                    continue
                i=targets.index(target)
                cal_x.append(source_terms(outside,target,raw[i],prior[i]))
                cal_y.append(response[:,t].mean(0))
                units.append([lab,target])
        features=np.stack(cal_x,axis=1);residual=np.stack(cal_y).copy();coef=np.zeros(4)
        for _ in range(12):
            for j,feature in enumerate(features):
                residual+=coef[j]*feature
                coef[j]=lad_gain(feature,residual)
                residual-=coef[j]*feature
        query=np.stack([source_terms(studies,t,raw[i],prior[i]) for i,t in enumerate(targets)],axis=1)
        added={'historical_multistudy':np.einsum('f,ftg->tg',coef,query),
               'matched_historical_mean':query[0],'matched_historical_sixteenth':query[0]/16,
               'source_reproducible_sixteenth':query[1]/16,'source_kolf_agreement_sixteenth':query[2]/16}
        values=np.concatenate([np.stack(list(added.values())),original])
        variability=core['variability'][cols]
        tune,loss=train_pilot(studies,variability)
        primary_hon=p['targets'].tolist()
        h1_cols=column_index(p['genes'],genes)
        with np.load(hon/'forecasts.npz') as raw_const,np.load(hon/'agreement.npz') as adapt:
            previous=project(p,raw_const,adapt,1/16,primary_hon)
        np.savez_compressed(output,genes=np.array(genes),targets=np.array(targets),methods=np.array(list(added)+methods),
                            predictions=values,variability=variability,pilot_parameters=np.array(tune),
                            prior_targets=np.array(primary_hon),prior_methods=previous['methods'],
                            prior_predictions=previous['predictions'][:,:,h1_cols])
    return dict(sha256=digest(output),fitted_parameters=coef.tolist(),historical_training_pairs=units,
                historical_sources=list(studies),pilot_parameters=list(tune),pilot_relative_error=loss,
                common_historical_genes=len(genes),source_forecasts_sha256=digest(a/'all-methods.npz'),
                historical_early_sha256=digest(a/'early.npz'),historical_late_sha256=digest(a/'late.npz'),
                historical_ding_sha256=digest(root/'ding_rg_observed.npz'),roster_sha256=digest(roster))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','root','roster','output'):
        p.add_argument(k,type=Path)
    args=vars(p.parse_args())
    summary=freeze(**args)
    args['output'].with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
