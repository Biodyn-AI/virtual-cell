"""Study 800. Decompose frozen RNA forecast errors by visible control measurements."""
import gzip
import json
import sys

import numpy as np

from scripts import systems_redistribution_assessment as assessment
from scripts.systems_serum_reader import BASE, REPO, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell.systems_source_field import draws_for

PLAN='docs/systems_redistribution_support_plan.md'
PLAN_PIN='eeb8ba38e550c2b8dda8350aa7c71952ef98821d9db8614eb3986d9b41e38bf2'
ACQUISITION='b410cacff6be787efa964e2b430c9c3e365ec7b477c77a2cbf08dc53d5d7ba76'
JOIN='550d2245a9b8d54094ce241a7097d86391ff2d16f55f43be78031e61ac3b5917'
ROOT=BASE/'2026-12-18-systems-redistribution-support'
SOURCE=BASE/'2026-12-18-systems-redistribution-assessment'
NOM,PAIR=assessment.NOMINEE,assessment.PAIR
MODELS=(NOM,'688.zero',PAIR,'profile_average','profile_median','profile_flat')
BINS=('both_zero','one_zero','both_positive')


def partition(control):
    """Only the input and polysome measurements visible at the reference index."""
    require(control.shape==(len(control),2,3) and np.isfinite(control).all() and (control>=0).all(),
            'Expected two finite nonnegative control measurements per rotation')
    return (control>0).sum(1)


def select(labels,p):
    bank=dict(zip(labels,p,strict=True))
    require(len(bank)==len(labels) and not bank['688.zero'].any(),'Duplicate method or nonzero null')
    bank[PAIR]=(bank['regional_core']+bank['regional_mixed'])/2
    return np.stack([bank[k] for k in MODELS])


def totals(control,y,p,chrom):
    """Each gene contributes to exactly one stratum per rotation."""
    category=partition(control)
    require(category.shape==y.shape==(len(chrom),3) and p.shape==(len(MODELS),*y.shape)
            and np.isfinite(y).all() and np.isfinite(p).all(),'Incomplete target or prediction')
    order=np.unique(chrom)
    errors=np.moveaxis(np.abs(p-y),0,-1)
    summary={}
    for i,name in enumerate((*BINS,'all')):
        mask=category==i if i<3 else np.ones_like(category,dtype=bool)
        counts=np.stack([mask[chrom==c].sum(0) for c in order])
        sums=np.stack([(errors[chrom==c]*mask[chrom==c,:,None]).sum(0) for c in order])
        summary[name]=dict(counts=counts,sums=sums,genes=int(mask.any(1).sum()),
                           zeros=int((mask & (y==0)).sum()))
    for key in ('counts','sums','zeros'):
        np.testing.assert_allclose(sum(summary[k][key] for k in BINS),summary['all'][key],
                                   atol=1e-10,rtol=1e-12)
    return summary


def limits(values):
    percentiles=None if not np.isfinite(values[1:]).all() else np.quantile(
        values[1:],[.025,.975,.0125,.9875]).tolist()
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                limits95=percentiles[:2] if percentiles else None,
                limits97_5=percentiles[2:] if percentiles else None)


def estimate(stats,draws):
    # Pool equally weighted rotations within chromosome before resampling.
    counts=stats['all']['counts']
    w=draws_for(len(counts),draws,689)
    weights=np.vstack([w[0],w[-draws:]])
    total=weights@counts.sum(1)
    combined=np.zeros((draws+1,len(MODELS)))
    rows={}
    for name,panel in stats.items():
        n=weights@panel['counts'].sum(1)
        sums=weights@panel['sums'].sum(1)
        conditional=np.divide(sums,n[:,None],out=np.full_like(sums,np.nan),where=n[:,None]>0)
        contribution=sums/total[:,None]
        if name in BINS:
            combined+=contribution
        else:
            np.testing.assert_allclose(combined,contribution,rtol=1e-12,atol=1e-12)
        models={}
        for i,k in enumerate(MODELS):
            models[k]=dict(error_sum=float(sums[0,i]),gain_sum=float(sums[0,i]-sums[0,0]),
                           mae=limits(conditional[:,i]),contribution=limits(contribution[:,i]),
                           gain=limits(conditional[:,i]-conditional[:,0]),
                           gain_contribution=limits(contribution[:,i]-contribution[:,0]))
        rows[name]=dict(observations=int(n[0]),genes=panel['genes'],share=float(n[0]/total[0]),
                        rotation_counts=panel['counts'].sum(0).tolist(),zeros=panel['zeros'],
                        zero_rate=float(panel['zeros']/n[0]) if n[0] else None,
                        invalid_draws=int((n[1:]==0).sum()),models=models)
    return rows


def compare(stats,rows,expected):
    counts,sums=stats['all']['counts'],stats['all']['sums']
    omitted=np.stack([np.delete(sums,j,axis=0).sum((0,1))/np.delete(counts,j,axis=0).sum()
                      for j in range(len(counts))])
    gaps=[]
    full=rows['all']['models']
    for i,label in enumerate(MODELS[1:],1):
        row=expected[label]
        gain=full[label]['gain']
        actual=[full[NOM]['mae']['point'],full[label]['mae']['point'],gain['point'],
                *gain['limits95'],*gain['limits97_5'],*(omitted[:,i]-omitted[:,0])]
        target=[row['loss'],row['rival_loss'],row['gain'],row['lower_95'],row['upper_95'],
                row['lower_97_5'],row['upper_97_5'],*row['omissions']]
        np.testing.assert_allclose(actual,target,atol=1e-10,rtol=0.)
        gaps.append(float(np.max(np.abs(np.subtract(actual,target)))))
    return max(gaps)


def reconcile(stats,labels,chrom,recorded):
    idx=[labels.index(k) for k in MODELS]
    order,n=np.unique(chrom,return_counts=True)
    np.testing.assert_array_equal(order,recorded['chromosomes'])
    np.testing.assert_array_equal(n,recorded['counts'])
    np.testing.assert_array_equal(stats['all']['counts'],np.repeat(n[:,None],3,1))
    v=stats['all']['sums'].transpose(1,0,2)
    raw=recorded['rotation_sums'][:,:,idx]
    np.testing.assert_allclose(v,raw,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(v.sum(1)/len(chrom),recorded['rotation_points'][:,idx],atol=1e-12,rtol=0.)
    np.testing.assert_allclose(v.sum((0,1))/(len(chrom)*3),recorded['points'][idx],atol=1e-12,rtol=0.)
    return float(np.abs(v-raw).max())


def run(score_pin):
    path=SOURCE/'scores/comparisons.json.gz'
    require(sha(path)==score_pin and sha(REPO/PLAN)==PLAN_PIN,'Assessment or plan changed')
    with gzip.open(path) as f:
        scores=json.load(f)
    require(scores['study']==798 and scores['nominee']==NOM and scores['pair']==PAIR
            and scores['acquisition']==ACQUISITION and scores['forecast']==JOIN
            and scores['plan']==assessment.PLAN and scores['seed']==689
            and scores['names']==assessment.METHODS and set(scores['panels'])==set(assessment.PANELS),
            'Wrong assessment release')
    root,issue,assays,source,locks=assessment.load(SOURCE,ACQUISITION,JOIN)
    require(locks==scores['locks'] and scores['issued']==issue['panels'] and
            source['files']==scores['files'],'Acquisition or prediction mismatch')
    output=ROOT/'assessment'
    output.mkdir()
    panels,checks={},{}
    for key,(site,q) in assessment.PANELS.items():
        normal_pressure()
        block=scores['panels'][key]
        raw=assays[site]
        packet=root/key/'forecasts.npz'
        require(sha(packet)==issue['files'][key+'/forecasts.npz'] and block['q']==q and
                block['genes']==len(raw),'Wrong packet or scale')
        with np.load(packet) as bank:
            chrom=bank['chromosome']
            y,_=assessment.targets(raw,bank['groups'],q)
            chosen=select(bank['labels'].tolist(),bank['predictions'])
        stats=totals(raw[:,0],y,chosen,chrom)
        previous=SOURCE/'scores'/(key+'.npz')
        require(sha(previous)==block['totals'],'Changed archived losses')
        with np.load(previous) as recorded:
            totals_gap=reconcile(stats,scores['labels'],chrom,recorded)
        out=output/(key+'.npz')
        with out.open('xb') as f:
            np.savez_compressed(f,chromosomes=np.unique(chrom),models=MODELS,
                                **{k+'_'+v:group[v] for k,group in stats.items() for v in ('sums','counts')})
        runs,gaps={},{}
        require(list(block['all']['runs']) in (['16384'],['16384','65536']),'Wrong draw schedule')
        for size,prior in block['all']['runs'].items():
            normal_pressure()
            runs[size]=estimate(stats,int(size))
            gaps[size]=compare(stats,runs[size],prior[NOM])
        checks[key]=dict(maximum_totals_gap=totals_gap,maximum_comparison_gap=gaps,
                         original=block['totals'],archive=sha(out))
        panels[key]=dict(site=site,q=q,genes=len(raw),runs=runs)
        print(key,[(k,r['observations'],r['models'][PAIR]['gain_contribution']['point'])
                   for k,r in runs['16384'].items()],flush=True)
    digest=write(output/'support.json',dict(study=800,plan=PLAN_PIN,acquisition=ACQUISITION,
                 forecast=JOIN,scores=score_pin,seed=689,models=MODELS,panels=panels))
    return write(ROOT/'verification.json',dict(study=800,passed=True,report=digest,panels=checks))


if __name__=='__main__':
    print(run(sys.argv[1]))
