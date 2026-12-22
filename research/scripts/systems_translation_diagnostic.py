"""Historical diagnosis of one-day conditional protein errors, with chromosome-held calibration."""
import argparse
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import re
import time

import numpy as np

from scripts.systems_translation_issue import ROOT, CHASE, clock_table, digest, validate_prior
from vhcell.systems_regulation import load_evidence
from vhcell.systems_translation import conditional, scrambled


VERSIONS=('raw','quarter','offset','quarter_offset','slope','affine')
FIXED='translation_fixed_pool'
FREE='translation_no_pool'
CLOCKS=('recorded','uniform_rna','uniform_protein','uniform','shuffle_known')
PLAN='docs/systems_translation_diagnostic_plan.md'
PLAN_SHA='a73a75fa467108627e57ad7dae4272cceef54bf37035087b2c2ea2c6e67d1689'
SCORE_SHA='49f45ae036ef1c54d65a1be04665572c808ab35918265527d7044f5e77c802ac'
ISSUE_SHA='f2f9b1b073b2f68faa7499acd39ba96558d810a41f20e4c63bf4ebd1a1d85faf'
PROTEIN_SHA='336586ce980ea14e988b27040c1d25125eb73e7e112a53d8b537889ebf91da1f'


def certify(x,y,slope,offset,u,free=True):
    # A feasible dual has |u| <= 1, x'u <= 0, and, for a free offset, sum(u)=0.
    # Tiny rounding violations are checked per unit and on the achieved loss scale.
    gap=float(abs(np.abs(y-slope*x-offset).mean()-u@y/len(y)))
    if (np.max(abs(u))>1+1e-10 or u@x>1e-9*max(1.,np.mean(abs(x))) or
            (free and abs(u.sum())>1e-9) or not np.isfinite(gap) or gap>1e-9):
        raise ArithmeticError(f'Uncertified median regression {gap}')
    return slope,offset,gap


def origin(x,y):
    nonzero=x!=0
    if not nonzero.any():
        return 0.,0.,0.
    ratios=y[nonzero]/x[nonzero]
    order=np.argsort(ratios)
    weights=np.cumsum(abs(x[nonzero][order]))
    slope=max(0.,ratios[order[np.searchsorted(weights,.5*weights[-1])]])
    u=np.sign(y-slope*x)
    tied=nonzero.copy()
    tied[nonzero]=(ratios==slope)
    if tied.any():
        u[tied]=0
        residual=-(u@x)/abs(x[tied]).sum()
        u[tied]=np.sign(x[tied])*np.clip(residual,-1.,1.)
    return certify(x,y,slope,0.,u,False)


def affine(x,y):
    """Minimize profiled absolute deviation and interpolate dual certificates across a kink."""
    center=np.median(x)
    scale=np.mean(abs(x-center))
    if scale==0:
        return 0.,float(np.median(y)),0.
    feature=(x-center)/scale

    def profile(b):
        response=y-b*feature
        m=np.median(response)
        u=np.sign(response-m)
        ties=u==0
        if ties.any():
            u[ties]=-u.sum()/ties.sum()
        return -(u@feature),u,m

    low=0.
    gl,ul,m=profile(low)
    if gl>=0:
        return certify(x,y,0.,m,ul)
    # By the triangle inequality the optimum of the normalized problem lies below 2*MAE(0).
    high=2*np.mean(abs(y-np.median(y)))+1e-10
    gh,uh,intercept=profile(high)
    if gh<0:
        raise ArithmeticError('Unbracketed affine slope')
    for _ in range(43):
        mid=(low+high)/2
        g,u,m=profile(mid)
        if g<0:
            low,gl,ul=mid,g,u
        else:
            high,gh,uh,intercept=mid,g,u,m
    dual=(gh*ul-gl*uh)/(gh-gl)
    slope=high/scale
    return certify(x,y,slope,intercept-center*slope,dual)


def crossfit(x,y,c):
    """Only the retained chromosomes enter either calibration function."""
    if (x.ndim!=2 or c.shape!=y.shape or x.shape[1]!=len(y) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or len(np.unique(c))<2):
        raise ValueError('Require aligned finite inputs on multiple chromosomes')
    p=np.empty((len(VERSIONS),*x.shape))
    b=np.empty((len(np.unique(c)),len(VERSIONS),len(x),2))
    worst=0.
    for j,k in enumerate(np.unique(c)):
        held=c==k
        train=y[~held]
        for i,v in enumerate(x):
            z=v[~held]
            s,_,g=origin(z,train)
            a,d,h=affine(z,train)
            worst=max(worst,g,h)
            b[j,:,i]=[(1.,0.),(.25,0.),(1.,np.median(train-z)),
                       (.25,np.median(train-.25*z)),(s,0.),(a,d)]
        p[:,:,held]=b[j,:,:,0,None]*x[None,:,held]+b[j,:,:,1,None]
    return p,b,worst


def nested(x,y,c):
    """Each deletion excludes that chromosome during fitting *and* scoring."""
    labels=np.unique(c)
    out=np.zeros((len(labels),len(x)))
    worst=0.
    # A double omission has the same training set in either direction.
    for i,first in enumerate(labels):
        for j in range(i+1,len(labels)):
            other=labels[j]
            retained=(c!=first)&(c!=other)
            for k,row in enumerate(x):
                a,d,g=affine(row[retained],y[retained])
                worst=max(worst,g)
                residual=abs(a*row+d-y)
                out[i,k]+=residual[c==other].sum()
                out[j,k]+=residual[c==first].sum()
    return out/np.array([(c!=label).sum() for label in labels])[:,None],worst


def clock_key(clock,mode):
    if mode=='translation':
        return 'translation' if clock=='recorded' else 'translation_'+clock
    if clock=='recorded' and mode=='partial_permuted':
        return 'translation_demand_shuffle'
    return ('translation_' if clock=='recorded' else clock+'_')+mode


def stratified(c,masks,rng):
    code=sum(masks[name]*v for name,v in [('finite_rna',8),('modeled',4),
                                           ('rna_measured',2),('protein_measured',1)])
    weights=c.demand.copy()
    for k in np.unique(code):
        rows=np.flatnonzero((code==k)&(weights>0))
        weights[rows]=rng.permutation(weights[rows])
    return weights


def expand(rna,c,masks,raw,repeats=31):
    """Rebuild the specified factorial without reading any protein response."""
    seen=np.isfinite(rna)
    z=np.where(seen,rna,0.)
    blank=replace(c,delay=np.full_like(z,10.),rna=np.full_like(z,240.),protein=np.full_like(z,1440.))
    options=[c,replace(blank,protein=c.protein),replace(c,protein=blank.protein),blank,scrambled(c,masks)]
    shuffled=np.random.default_rng(614).permutation(c.demand)
    bank=dict(raw)

    def store(name,vector):
        v=np.where(seen,vector,0.)
        if name in bank and not np.allclose(bank[name],v,rtol=0.,atol=1e-11):
            raise ValueError(f'Changed prior prediction {name}')
        bank.setdefault(name,v)

    for name,clock in zip(CLOCKS,options,strict=True):
        ordinary=conditional(z,clock)
        permuted=conditional(z,replace(clock,demand=shuffled))
        np.testing.assert_array_equal(ordinary['no_pool'],permuted['no_pool'])
        for key in ('translation','no_pool','fixed_pool'):
            store(clock_key(name,key),ordinary[key])
        store(clock_key(name,'partial_permuted'),permuted['translation'])
        store(clock_key(name,'fixed_permuted'),permuted['fixed_pool'])
    rng=np.random.default_rng(617)
    for j in range(repeats):
        weights=stratified(c,masks,rng)
        store(f'permutation_{j:02d}',conditional(z,replace(c,demand=weights))['fixed_pool'])
    return bank


def aggregate(values,idx):
    sizes=np.bincount(idx)
    totals=np.stack([np.bincount(idx,weights=v) for v in values],axis=1)
    return totals,sizes


def bootstrap(width,n=16384):
    draws=np.random.default_rng(617).integers(width,size=(n,width))
    freq=np.bincount((draws+width*np.arange(n)[:,None]).ravel(),minlength=n*width).reshape(n,width)
    return np.vstack([np.ones(width),1-np.eye(width),freq])


def duplicate_labels(labels,values):
    # Reject by a small subset first. Confirm the full array before recording a match.
    probe=values[:,np.linspace(0,values.shape[1]-1,min(11,values.shape[1]),dtype=int)]
    duplicates={}
    for i,v in enumerate(values):
        for j in np.flatnonzero(np.max(abs(probe[:i]-probe[i]),axis=1)<=1e-10):
            if np.max(abs(v-values[j]))<=1e-10:
                duplicates[labels[i]]=labels[j]
                break
    return duplicates


def comparisons(names):
    contrasts=[]
    for mode in VERSIONS:
        prefix=mode+'/'
        a=prefix+FIXED
        for other in names:
            if other!=FIXED:
                contrasts.append((a,prefix+other,None,None))
        for clock in CLOCKS[1:]:
            b=prefix+clock_key(clock,'fixed_pool')
            free=prefix+clock_key(clock,'no_pool')
            contrasts.extend([(b,free,None,None),(b,prefix+clock_key(clock,'fixed_permuted'),None,None),
                              (a,prefix+FREE,b,free)])
        for k in ('zero','rna_0020','rna_1000',FREE,'translation'):
            contrasts.append((a,'raw/'+k,None,None))
        for other in VERSIONS:
            if other!=mode:
                contrasts.append((a,other+'/'+FIXED,None,None))
    return list(dict.fromkeys(contrasts))


def paired_effects(panel,cost,chroms,labels,contrasts,draws=16384):
    roster,idx=np.unique(chroms,return_inverse=True)
    total,n=aggregate(cost,idx)
    w=bootstrap(len(n),draws)
    weights=w/(w@n)[:,None]
    position={key:i for i,key in enumerate(labels)}
    out,omitted=[],[]
    for start in range(0,len(contrasts),32):
        block=contrasts[start:start+32]
        i,j,h,k=[[position[x] if x is not None else 0 for x in col] for col in zip(*block)]
        saving=total[:,j]-total[:,i]-(total[:,k]-total[:,h])
        means=weights@saving
        baseline=weights@total[:,j]
        percent=np.divide(100*means,baseline,where=baseline>0,out=np.full_like(means,np.nan))
        levels=[.025,.975,.0125,.9875]
        ci=np.quantile(means[-draws:],levels,axis=0)
        pci=np.quantile(percent[-draws:],levels,axis=0)
        for t,(trial,rival,a,b) in enumerate(block):
            keys=dict(panel=panel,trial=trial,rival=rival,interaction='' if a is None else a+' vs '+b)
            deleted=means[1:1+len(n),t]
            out.append(dict(**keys,gain=means[0,t],pct=percent[0,t] if a is None else None,
                            lower95=ci[0,t],upper95=ci[1,t],lower975=ci[2,t],upper975=ci[3,t],
                            pct_lower95=pci[0,t] if a is None else None,pct_upper95=pci[1,t] if a is None else None,
                            pct_lower975=pci[2,t] if a is None else None,pct_upper975=pci[3,t] if a is None else None,
                            omission_min=deleted.min(),omission_max=deleted.max(),chromosomes=len(n),
                            favorable_omissions=int(sum(deleted>0)),favorable_chromosomes=int(sum(saving[:,t]>0))))
            omitted.extend(dict(**keys,omitted=ch,gain=g) for ch,g in zip(roster,deleted))
    return out,omitted


def subgroups(masks):
    for name in ('rna_measured','protein_measured','span_known','demand','finite_rna'):
        for value in (True,False):
            yield name+'_'+str(int(value)),masks[name]==value
    for i in (0,1):
        for j in (0,1):
            yield f'rna{i}_protein{j}',(masks['rna_measured']==i)&(masks['protein_measured']==j)


def csv_table(path,rows):
    if not rows:
        raise ValueError(f'No entries for {path.name}')
    stream=gzip.open(path,'xt',newline='') if path.suffix=='.gz' else path.open('x',newline='')
    with stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def directory(analyses,name):
    return analyses/('2026-12-18-systems-'+name)


def checked(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Unexpected file {path.name}')
    return path


def features(analyses):
    packet=directory(analyses,'translation/issued')
    receipt=json.loads(checked(packet/'issued.json',ISSUE_SHA).read_bytes())
    for name,pin in receipt['inputs'].items():
        checked(directory(analyses,name),pin)
    for name,pin in receipt['code'].items():
        checked(ROOT/name,pin)
    with np.load(checked(packet/'protein.npz',receipt['files']['protein.npz'])) as f:
        genes=f['genes']
        masks={k:f[k] for k in ('modeled','matched','finite_rna','rna_measured','protein_measured','demand','span_known')}
        raw=dict(zip(f['names'].tolist(),f['predictions'][:,:,0],strict=True))
    assert list(raw)==receipt['methods'] and len(genes)==7245 and len(raw)==53
    assert np.array_equal(masks['matched'],masks['modeled'] & masks['finite_rna'])
    evidence=load_evidence(directory(analyses,'cell/sources'),ROOT/CHASE)
    with directory(analyses,'cell/issued/kinetics.csv').open() as f:
        original=validate_prior(evidence,list(csv.DictReader(f)))
    c,support=clock_table(evidence,genes,original)
    for k,v in support.items():
        np.testing.assert_array_equal(masks[k],v)
    response=np.where(masks['finite_rna'],raw['rna_1000'],np.nan)
    bank=expand(response,c,masks,raw)
    if not np.isfinite(np.stack(list(bank.values()))).all():
        raise ValueError('Nonfinite predictions')
    chrom=[]
    for gene in genes:
        location=evidence.catalog[gene][1]
        if location in ('mitochondria','not on reference assembly'):
            chrom.append('MT' if location=='mitochondria' else 'unplaced')
        else:
            chrom.append(re.fullmatch(r'(1[0-9]|2[0-2]|[1-9]|X|Y)(?:cen.*| .*)?',location)[1])
    return genes,masks,np.asarray(chrom),bank


def labels_and_checks(analyses,genes,masks,chrom,bank):
    assay=directory(analyses,'protein-reference/score_only/protein.npz')
    with np.load(checked(assay,PROTEIN_SHA)) as f:
        np.testing.assert_array_equal(f['genes'],genes)
        np.testing.assert_array_equal(f['minutes'],[60,1440])
        y=f['log2fc'][:,1].copy()
    path=directory(analyses,'translation-test/comparisons.json.gz')
    with gzip.open(checked(path,SCORE_SHA)) as f:
        report=json.load(f)
    assert report['issued']==ISSUE_SHA
    panels={'matched':masks['matched'],'all':np.ones_like(y,bool),
            'outside':masks['finite_rna'] & ~masks['modeled']}
    gap=0.
    for name,mask in panels.items():
        prior=report['panels'][name]
        rows=mask & np.isfinite(y)
        panels[name]=rows
        assert prior['eligible']==mask.sum() and prior['observed']==rows.sum()
        roster,counts=np.unique(chrom[rows],return_counts=True)
        assert roster.tolist()==prior['chromosomes'] and counts.tolist()==prior['counts']
        for key in list(bank)[:53]:
            gap=max(gap,abs(np.abs(bank[key][rows]-y[rows]).mean()-prior['metrics'][key]['mae']))
        blend=[r for r in prior['comparisons'] if r['comparison']=='75%:zero+translation_fixed_pool']
        assert blend
        for r in blend:
            gap=max(gap,abs(np.abs(.25*bank[FIXED][rows]-y[rows]).mean()-r['rival_loss']))
    if gap>1e-12:
        raise ArithmeticError(f'Historical score discrepancy {gap}')
    return y,panels,float(gap)


def summarize(panel,cols,values,cost,y,weights,masks):
    aliases=duplicate_labels(cols,values)
    summary,groups=[],[]
    slopes,offsets=weights.reshape((len(weights),len(cols),2)).mean(0).T
    for i,name in enumerate(cols):
        p=values[i]
        corr=np.corrcoef(p,y)[0,1] if np.ptp(p)>0 and np.ptp(y)>0 else None
        summary.append(dict(panel=panel,method=name,n=len(y),mae=cost[i].mean(),
                            median_ae=np.median(cost[i]),bias=np.mean(p-y),mse=cost[i]@cost[i]/len(y),
                            correlation=corr,mean_slope=slopes[i],mean_offset=offsets[i],
                            alias=aliases.get(name,'')))
    for label,take in subgroups(masks):
        count=take.sum()
        mae=cost[:,take].mean(1) if count else [None]*len(cols)
        for key,val in zip(cols,mae):
            groups.append(dict(panel=panel,group=label,n=count,method=key,mae=val))
    return summary,groups


def refit(panel,names,x,y,c):
    focal=[FIXED,FREE,'zero','rna_1000','uniform_protein_fixed_pool','uniform_fixed_pool',
           'translation_fixed_permuted','shuffle_known_fixed_pool']
    scores,worst=nested(x[[names.index(k) for k in focal]],y,c)
    rows=[]
    for i,chrom in enumerate(np.unique(c)):
        zero=np.mean(abs(y[c!=chrom]))
        for name,value in [('raw/zero',zero)]+[('affine/'+k,scores[i,j]) for j,k in enumerate(focal) if j]:
            rows.append(dict(panel=panel,omitted=chrom,trial='affine/'+FIXED,rival=name,
                             trial_loss=scores[i,0],rival_loss=value,gain=value-scores[i,0]))
    return rows,worst


def evaluate(analyses,folder):
    started=time.monotonic()
    if not __debug__:
        raise RuntimeError('Assertions required')
    checked(ROOT/PLAN,PLAN_SHA)
    folder.mkdir(exist_ok=False)
    genes,masks,chrom,bank=features(analyses)
    names=list(bank)
    inputs=np.stack(list(bank.values()))
    with (folder/'features.npz').open('xb') as f:
        np.savez_compressed(f,names=names,predictors=inputs,chrom=chrom,genes=genes,**masks)
    print('Predictors frozen',len(names),digest(folder/'features.npz'),flush=True)
    y,panels,reference_gap=labels_and_checks(analyses,genes,masks,chrom,bank)
    print('Reference replay',reference_gap,flush=True)
    status=dict(protocol=PLAN_SHA,prior=SCORE_SHA,issue=ISSUE_SHA,protein=PROTEIN_SHA,
                historical_gap=reference_gap,labels=len(names),draws=16384,seed=617,panels={})
    cols=[m+'/'+name for m in VERSIONS for name in names]
    contrasts=comparisons(names)
    metrics,effects,refitted=[],[],[]
    whole=None
    for panel in ('all','matched','outside'):
        selected=panels[panel]
        x,obs,c=inputs[:,selected],y[selected],chrom[selected]
        roster=np.unique(c)
        print('Calibrating',panel,len(obs),len(roster),time.monotonic()-started,flush=True)
        forecast,b,gap=crossfit(x,obs,c)
        if panel=='all':
            whole=forecast,b,roster
        with (folder/f'{panel}.npz').open('xb') as f:
            np.savez_compressed(f,index=np.flatnonzero(selected),versions=VERSIONS,names=names,
                                predictions=forecast,coefficients=b,chromosomes=roster)
        print('Nested omissions',panel,time.monotonic()-started,flush=True)
        rows,nested_gap=refit(panel,names,x,obs,c)
        refitted.extend(rows)
        variants={panel:(forecast,b)}
        if panel!='all':
            mask=selected[panels['all']]
            variants[panel+'_common']=(whole[0][:,:,mask],whole[1])
        for key,(pred,coeff) in variants.items():
            label_masks={k:v[selected] for k,v in masks.items()}
            values=pred.reshape(-1,len(obs))
            cost=abs(values-obs)
            summary,groups=summarize(key,cols,values,cost,obs,coeff,label_masks)
            stats,omitted=paired_effects(key,cost,c,cols,contrasts)
            csv_table(folder/f'{key}_groups.csv.gz',groups)
            csv_table(folder/f'{key}_omitted.csv.gz',omitted)
            effects.extend(stats)
            metrics.extend(summary)
            status['panels'][key]=dict(n=len(obs),chromosomes=len(roster),forecasts=len(cols),
                aliases=sum(bool(r['alias']) for r in summary),comparisons=len(stats),
                omission_count=len(omitted),groups=len(groups),dual_gap=gap if key==panel else status['panels']['all']['dual_gap'],
                nested_gap=nested_gap if key==panel else None)
            print('Checked',key,status['panels'][key],time.monotonic()-started,flush=True)
        del variants,values,cost,pred
    csv_table(folder/'effects.csv',effects)
    csv_table(folder/'metrics.csv',metrics)
    csv_table(folder/'refitted.csv',refitted)
    status.update(effects=len(effects),metrics=len(metrics),refitted=len(refitted))
    status['files']={p.name:digest(p) for p in sorted(folder.iterdir())}
    with (folder/'summary.json').open('x') as f:
        json.dump(status,f,indent=2,allow_nan=False)
    print('Complete',digest(folder/'summary.json'),time.monotonic()-started,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analyses',type=Path)
    parser.add_argument('folder',type=Path)
    evaluate(**vars(parser.parse_args()))
