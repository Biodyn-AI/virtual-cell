"""Study 813. Score the frozen external RNA redistribution forecasts separately."""
import gzip
import json
import sys

import numpy as np

from scripts import systems_redistribution_assessment as core
from scripts import systems_redistribution_contest as prior
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, verify, write
from vhcell.systems_comparison import diagnostics
from vhcell.systems_field import build_field
from vhcell.systems_source_field import draws_for


PLAN='docs/systems_redistribution_external_assessment_plan.md'
PIN='70e728623963cce2b20b4bb73bffba07133c16b35b1bedfb0d440c0058af3f39'
PREFIX='2026-12-18-systems-redistribution-external-'
ROOT=BASE/(PREFIX+'assessment')
FORECAST=BASE/(PREFIX+'predictions')
SITES={'drug':{'NYU':2,'MontrealC':3,'MontrealD':3},'state':{'Brown':3,'Leuven':3}}
INDEPENDENT={'drug':('NYU','MontrealC'),'state':('Brown','Leuven')}
PRIMARY='four_adjustment'
SECONDARY='profile_average'
NOMINEES=(PRIMARY,SECONDARY)
METHODS=core.METHODS+prior.TRIPLES+prior.EXTRA
LEAD=('unrestricted','refits_all','field')
TRIGGER=(*LEAD,'refits')
LEVELS=('95','97_5','98_75','99_375')
SEED=689


def panels(experiment):
    return {site+'_'+suffix:(site,q) for suffix,q in [('primary',.1),('sensitivity',1.)]
            for site in SITES[experiment]}


def field():
    labels,spec=build_field(METHODS)
    a,b=np.array([s[:2] for s in spec]).T
    groups={}
    for m in NOMINEES:
        j=labels.index(m)
        same=a==b
        keep=(a!=j)&(b!=j)
        masks=dict(unrestricted=np.arange(len(labels))!=j,field=keep,own_pairs=~keep&~same,
                   refits_all=a>=115,refits=(a>=115)&keep,refits_single=(a>=115)&same,
                   original=b<185,previous=b<188,singles=same,pairs=~same,direct=b<115)
        for k,members in [('matched',core.CONTROLS),('conventional',core.CONVENTIONAL)]:
            inside=np.isin(METHODS,members)
            masks[k]=inside[a]&inside[b]
        groups[m]={k:np.flatnonzero(mask&masks['unrestricted']) for k,mask in masks.items()}
        require(len(labels)==57526 and len(groups[m]['matched'])==12 and
                len(groups[m]['conventional'])==925 and len(groups[m]['refits_all'])==9800,
                'Competition changed')
    return labels,spec,groups


def targets(raw,folds,q):
    require(raw.shape==(len(folds),2,2,raw.shape[-1]) and raw.shape[-1] in (2,3)
            and set(folds)==set(range(4)) and q in (.1,1.),'Invalid panel')
    y=prior.old.targets(raw,folds,q)
    ref=np.empty_like(y)
    for k in range(4):
        test=folds==k
        scale=core.profile.split._scale(raw[~test])
        known,ref[test]=core.profile.split._target(raw[test],scale,q)
        np.testing.assert_array_equal(y[test],known['y'])
    return y,ref


def summarize(model,group,winner,count,own,rival,draws):
    gain=rival-own
    rel=np.divide(100*gain,rival,out=np.full_like(gain,np.nan),where=rival>0.)
    row=dict(model=model,comparison=group,winner=winner,rivals=count,draws=draws,
             loss=float(own[0]),rival_loss=float(rival[0]),gain=float(gain[0]),
             gain_pct=float(rel[0]) if rival[0]>0 else None,omissions=gain[1:-draws].tolist(),
             undefined=int((rival[-draws:]==0).sum()))
    for suffix,column in [('',gain),('_pct',rel)]:
        tails=np.quantile(column[-draws:],[.025,.975,.0125,.9875,.00625,.99375,.003125,.996875])
        for level,pair in zip(LEVELS,tails.reshape(4,2),strict=True):
            for side,value in zip(('lower','upper'),pair,strict=True):
                row[side+suffix+'_'+level]=float(value) if np.isfinite(value) else None
    if group in TRIGGER and row['gain']>0:
        rate=.00625 if model==PRIMARY else .003125
        values=gain[-draws:]
        lower={str(k):float(np.quantile(values,rate/k)) if rate*draws/k>=1 else None
               for k in (2,4,10,100,196,1000,57526)}
        row['search']=dict(nonpositive=int(np.count_nonzero(values<=0)),minimum=float(values.min()),
                           resolution=1/draws,lower=lower,expected={k:rate*draws/int(k) for k in lower})
    return row


def compare(x,n,ref,names,individuals,groups,draws,focus=prior.CANDIDATES):
    """Prune only strict chromosome-wise losses to the fixed group winner."""
    w=draws_for(len(n),draws,SEED)
    denominator=w@n
    full=(w[:len(n)+1]@x)/denominator[:len(n)+1,None]
    roster={}
    owners=set(range(individuals))
    retained=np.zeros(len(names),bool)
    retained[:individuals]=True
    for model,sets in groups.items():
        for key,ids in sets.items():
            choice=ids[full[:,ids].argmin(1)]
            owners.add(int(choice[0]))
            margin=(x[:,ids]-x[:,choice[:1]])/n[:,None]
            active=ids[margin.min(0)<=1.e-10]
            retained[active]=True
            roster[model,key]=(choice,active,np.full(len(w),np.inf))
    ids=np.flatnonzero(retained)
    sets={k:np.isin(ids,v[1]) for k,v in roster.items()}
    costs={}
    for start in range(0,len(ids),64):
        part=slice(start,start+64)
        block=np.asfortranarray((w@x[:,ids[part]])/denominator[:,None])
        for j,i in enumerate(ids[part]):
            if i in owners:
                costs[names[i]]=block[:,j].copy()
        for k,mask in sets.items():
            if mask[part].any():
                low=roster[k][2]
                subset=block if mask[part].all() else block[:,mask[part]]
                np.minimum(low,subset.min(1),out=low)
    rows={}
    costs['reference']=w@ref/denominator
    for model in focus:
        opponents=[names[i] for i in sorted(owners)]+['reference'] if model in groups else focus
        rows[model]={other:summarize(model,other,other,1,costs[model],costs[other],draws)
                     for other in opponents if other!=model}
    for (model,key),(choice,ids,minimum) in roster.items():
        np.testing.assert_allclose(minimum[:len(choice)],full[np.arange(len(choice)),choice],
                                   rtol=0.,atol=2.e-13)
        r=summarize(model,key,names[choice[0]],len(groups[model][key]),costs[model],minimum,draws)
        r['retained']=len(ids)
        r['omission_winners']=[names[i] for i in choice[1:]]
        rows[model][key]=r
    rows['reference']={'688.zero':summarize('reference','688.zero','688.zero',1,costs['reference'],
                                            costs['688.zero'],draws)}
    return rows


def decision(experiment,by_site):
    require(set(by_site)==set(SITES[experiment]),'Missing enrolled site')
    def passed(model,level):
        return all(by_site[s][level][model][k] for s in INDEPENDENT[experiment] for k in LEAD)
    return dict(primary=passed(PRIMARY,'98_75'),secondary=passed(SECONDARY,'99_375'),
                simultaneous=all(passed(m,'99_375') for m in NOMINEES))


def validate(bank,all_chrom,r,min_genes=10000,min_chrom=20):
    require(set(bank)=={'common','chromosome','groups','labels','predictions'},'Malformed packet')
    axis,chrom,p=bank['common'],bank['chromosome'],bank['predictions']
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and min_genes<=len(axis)<=len(all_chrom)
            and axis[0]>=0 and axis[-1]<len(all_chrom) and np.all(axis[1:]>axis[:-1])
            and len(np.unique(chrom))>=min_chrom and p.shape==(196,len(axis),r)
            and np.isfinite(p).all() and not p[METHODS.index('688.zero')].any(),'Invalid cohort or forecast')
    np.testing.assert_array_equal(bank['labels'],METHODS)
    np.testing.assert_array_equal(chrom,all_chrom[axis])
    np.testing.assert_array_equal(bank['groups'],core.profile.split.split_axis(chrom))
    for j in range(1,r):
        np.testing.assert_array_equal(p[:115,:,0],p[:115,:,j])
    fixed=prior.old.mixtures(dict(zip(METHODS,p,strict=True)))
    for k in prior.TRIPLES:
        np.testing.assert_array_equal(p[METHODS.index(k)],fixed[k])


def enrolled(experiment,note,acquisition,locks):
    require(note['study']=={'drug':811,'state':814}[experiment] and note['synthetic'] is False
            and note['lock']==acquisition and note['locks']==locks
            and set(note['files'])=={s+'.npz' for s in SITES[experiment]},'Acquisition mismatch')


def repeat(rows):
    return any(rows[m][k]['gain']>0 for m in NOMINEES for k in TRIGGER)


def judge(runs,sizes=(16384,65536)):
    schedule=sizes if repeat(runs[str(sizes[0])]) else sizes[:1]
    require(list(runs)==list(map(str,schedule)),'Missing or unexpected resampling pass')
    checks={level:{} for level in LEVELS}
    for model,entries in runs[str(sizes[0])].items():
        common=set.intersection(*(set(run[model]) for run in runs.values()))
        for level in LEVELS:
            checks[level][model]={}
            for k in sorted(common):
                rows=[run[model][k] for run in runs.values()]
                passed=all(min(row['gain'],row['lower_'+level],*row['omissions'])>0 for row in rows)
                checks[level][model][k]=passed
    return checks


def panel(folder,key,bank,raw,q,labels,spec,groups,sizes=(16384,65536)):
    y,ref=targets(raw,bank['groups'],q)
    p=bank['predictions']
    chrom=bank['chromosome']
    order,n=np.unique(chrom,return_counts=True)
    v=prior.rotation_sums(y,p,chrom,spec,[np.arange(len(spec))],[0])
    r=np.stack([np.abs(y[chrom==c]-ref[chrom==c]).sum(0) for c in order],axis=1)
    np.testing.assert_allclose(v.sum(1)[:,:len(p)]/len(y),np.abs(p-y).mean(1).T,
                               atol=2.e-12,rtol=0.)
    packet=prior.loss_packet(v,order,n)
    path=folder/(key+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,**packet,reference=r)
    result=dict(totals=sha(path),chromosomes=order.tolist(),genes=len(y),q=q,serial={})
    for model in NOMINEES:
        for comparison in LEAD:
            ids=groups[model][comparison]
            z=packet['sums']
            result['serial'][model+'/'+comparison]=core.profile.oxygen.sensitivity(
                z[:,ids]-z[:,[labels.index(model)]],n,.05/(813*814*8))
    candidates=dict(zip(METHODS,p,strict=True),reference=ref)
    endpoints={'all':tuple(range(len(v)))}
    endpoints.update({k.replace('single','omit'):idx for k,idx in prior.rotation_indices(len(v)).items()})
    cache={}
    for endpoint,ids in endpoints.items():
        normal_pressure()
        if ids not in cache:
            runs,metrics={},{}
            for label,estimate in candidates.items():
                a,b=y[:,ids],estimate[:,ids]
                metrics[label]=dict(diagnostics(a,b),sign_agreement=float((np.sign(a)==np.sign(b)).mean()))
            sums=v[list(ids)].mean(0)
            reference=r[list(ids)].mean(0)
            for draws in sizes:
                normal_pressure()
                rows=compare(sums,n,reference,labels,len(METHODS),groups,draws)
                runs[str(draws)]=rows
                if not repeat(rows):
                    break
            cache[ids]=dict(runs=runs,metrics=metrics,decisions=judge(runs,sizes))
            print(key,endpoint,list(runs),flush=True)
        result[endpoint]=cache[ids]
    return result


def manifest(root,repo=REPO):
    path=root/'frozen.sha256'
    members={}
    for line in path.read_text().splitlines():
        pin,name=line.split('  ',1)
        name=name.removeprefix('./')
        require(name not in members,'Duplicate manifest entry')
        members[name]=pin
    verify(root,members)
    require('program.json' in members,'Program registry not frozen')
    verify(repo,receipt(root/'program.json',members['program.json']))
    return sha(path)


def authenticate(root,note,signature,keys):
    require(set(note['panels'])==set(keys) and note==dict(signature,panels=note['panels'],files=note['files']),
            'Unmatched forecast procedure')
    files={}
    for k in keys:
        folder=root/k
        item=receipt(folder/'issued.json',note['panels'][k])
        require(item==dict(signature,panel=k,files=item['files']),'Different panel procedure')
        verify(folder,item['files'])
        files[k+'/forecasts.npz']=item['files']['forecasts.npz']
    require(note['files']==files,'Inconsistent joined forecast hashes')


def simultaneous(pairs):
    return all(r['simultaneous'] for r in pairs.values()) if set(pairs)==set(SITES) else None


def load(experiment,acquisition,join,lock):
    require(experiment in SITES and sha(REPO/PLAN)==sha(ROOT/'plan.md')==PIN
            and manifest(ROOT)==lock,'Incorrect procedure or assessment freeze')
    fit=manifest(FORECAST)
    roots=BASE/(PREFIX+experiment)
    source=roots/'issued'
    recorded=receipt(source/'issued.json',acquisition)
    locks={'812':fit,'813':lock}
    enrolled(experiment,recorded,sha(roots/'frozen.sha256'),locks)
    root=FORECAST/experiment/'predictions'
    issue=receipt(root/'issued.json',join)
    signature=dict(study=812,experiment=experiment,synthetic=False,methods=METHODS,
                   nominee=PRIMARY,secondary=SECONDARY,acquisition=acquisition,lock=fit)
    authenticate(root,issue,signature,panels(experiment))
    axis,external=None,None
    atlas=np.asarray(core.atlas.reference().chromosome)
    for k,(site,q) in panels(experiment).items():
        normal_pressure()
        with np.load(root/k/'forecasts.npz') as submitted:
            packet=dict(submitted)
        validate(packet,atlas,SITES[experiment][site])
        if axis is None:
            axis=packet['common']
            external=packet['predictions'][:115,:,0].copy()
        np.testing.assert_array_equal(packet['common'],axis)
        np.testing.assert_array_equal(packet['predictions'][:115,:,0],external)
        del packet
    # Open only this task's count matrices, after every forecast has passed.
    verify(source,recorded['files'])
    assays={}
    for site,r in SITES[experiment].items():
        with np.load(source/(site+'.npz')) as observed:
            require(set(observed.files)=={'common','raw'},'Unknown assay keys')
            np.testing.assert_array_equal(observed['common'],axis)
            raw=observed['raw']
        require(raw.shape==(len(axis),2,2,r) and raw.dtype.kind in 'ifu'
                and np.isfinite(raw).all() and (raw>=0).all() and raw.max()<2**53
                and np.array_equal(raw,np.floor(raw)),'Invalid counts')
        assays[site]=raw
    return root,issue,assays,dict(locks,acquisition=recorded['lock'])


def assess(experiment,acquisition,join,lock):
    root,issue,assays,locks=load(experiment,acquisition,join,lock)
    names,spec,groups=field()
    dest=ROOT/experiment/'scores'
    dest.mkdir(parents=True)
    records={}
    for k,(site,q) in panels(experiment).items():
        normal_pressure()
        path=prior.old.checked(root/k/'forecasts.npz',issue['files'][k+'/forecasts.npz'])
        with np.load(path) as bank:
            record=panel(dest,k,dict(bank),assays[site],q,names,spec,groups)
        write(dest/(k+'.json'),record)
        records[k]=record
    decisions={}
    for scale in ('primary','sensitivity'):
        by_site={s:records[s+'_'+scale]['all']['decisions'] for s in SITES[experiment]}
        decisions[scale]=decision(experiment,by_site)
    report=dict(study=813,plan=PIN,experiment=experiment,acquisition=acquisition,join=join,
                locks=locks,issued=issue['panels'],nominee=PRIMARY,secondary=SECONDARY,
                names=METHODS,labels=names,seed=SEED,panels=records,decisions=decisions,
                groups={m:{k:ids.tolist() for k,ids in g.items()} for m,g in groups.items()})
    require(manifest(ROOT)==lock and manifest(FORECAST)==locks['812'] and
            sha(root/'issued.json')==join,'Changed sources during assessment')
    path=dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    return sha(path)


if __name__=='__main__':
    print(assess(*sys.argv[1:]),flush=True)
