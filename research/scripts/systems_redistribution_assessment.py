"""Study 798. Score two frozen conditional RNA forecasts in two human cell experiments."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_redistribution_profiles as profile
from scripts import systems_serum_roster as atlas
from scripts.systems_serum_reader import REPO, receipt, require, safe
from scripts.systems_serum_test import normal_pressure, sha, verify
from vhcell.systems_comparison import averages, diagnostics
from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import compare, draws_for, screen, summary


PLAN = '1323043dffebae325b8fdaf78855cf71ad3f2522ca23e97acca640cc18f4680e'
SITES = ('Colorado', 'Karolinska')
PANELS = {site+'_'+setting:(site,q) for setting,q in [('primary',.1),('sensitivity',1.)]
          for site in SITES}
METHODS = profile.METHODS
NOMINEE, PAIR = 'profile_consensus', '50%:regional_core+regional_mixed'
NET = 'profile_median'
CONTROLS = ['profile_flat','profile_boost','profile_ridge']
CONVENTIONAL = ['688.zero', *METHODS[116:127], '696.ridge_assay','696.ridge_joint',
                '696.median','696.support_median','direct_median','direct_mean',
                'annotated_direct_median','annotated_direct_mean','regional_boost',
                'regional_linear',*CONTROLS]
LEAD = ('unrestricted','field')
SEED = 689
SIZES = (16384,65536)


def field():
    labels,spec = build_field(METHODS)
    a,b = np.array([s[:2] for s in spec]).T
    direct,old = b<115,b<173
    same,refit = a==b,a>=115
    groups = {}
    families = {'765.'+k:v for k,v in profile.regional.families(METHODS[:173]).items()}
    for name in (NOMINEE,PAIR):
        j = labels.index(name)
        other = np.arange(len(spec))!=j
        components = spec[j][:2]
        eligible = ~np.isin(a,components) & ~np.isin(b,components)
        masks = dict(unrestricted=other,field=eligible,singles=same,pairs=~same,
                     own_pairs=~eligible & ~same,historical=old,previous_refits=old & refit,
                     previous_single=old & refit & same,refits_all=refit,refits=refit & eligible,
                     refits_single=refit & same,direct=direct,hybrid=eligible & ~direct & ~refit,
                     new=eligible & ~old,profiles=eligible & (a>=173),profiles_all=a>=173,
                     profiles_single=(a>=173) & same)
        for key,members in dict(families,controls=CONTROLS,conventional=CONVENTIONAL).items():
            included = np.isin(METHODS,members)
            masks[key] = included[a] & included[b]
        groups[name] = {k:np.flatnonzero(mask & other) for k,mask in masks.items()}
        require(len(groups[name]['unrestricted'])==51244 and all(len(x) for x in groups[name].values())
                and not set(labels).intersection(masks), 'Incomplete competition')
    return labels,spec,groups


def targets(raw,folds,q):
    """Apply the 754 held-fold scale and complement without changing its signed reader."""
    if (q not in (.1,1.) or raw.shape!=(len(folds),2,2,3) or folds.shape!=(len(raw),)
            or set(folds)!=set(range(4)) or not np.isfinite(raw).all() or raw.min()<0):
        raise ValueError('Invalid three-rotation count packet')
    y = np.empty((len(raw),3))
    ref = np.empty_like(y)
    for k in range(4):
        held = folds==k
        scale = profile.split._scale(raw[~held])
        levels = np.log2(1 + raw[held]/(q*scale))
        change = levels[:,1]-levels[:,0]
        ref[held] = change[:,1]-change[:,0]
        for j in range(3):
            other = np.delete(change,j,axis=2).mean(2)
            y[held,j] = other[:,1]-other[:,0]
        check,single = profile.split._target(raw[held],scale,q)
        np.testing.assert_array_equal(y[held],check['y'])
        np.testing.assert_array_equal(ref[held],single)
    return y,ref


def totals(y,ref,p,chrom,spec):
    require(y.shape==ref.shape==(len(chrom),3) and p.shape[1:]==y.shape
            and np.isfinite(y).all() and np.isfinite(ref).all(), 'Missing observations')
    order = np.unique(chrom).tolist()
    values = []
    for j in range(3):
        normal_pressure()
        block,n = losses(y[:,j:j+1],p[:,:,j:j+1],chrom,order,spec)
        values.append(block)
    r = np.stack([abs(y[chrom==c]-ref[chrom==c]).sum(0) for c in order],axis=1)
    v = np.stack(values)
    np.testing.assert_allclose(v.mean(0).sum(0)[:len(p)]/len(y),abs(p-y).mean((1,2)),
                               rtol=2e-13,atol=2e-13)
    return v,n,r,order


def search(v,n,ids,idx,winner,weights):
    draws = len(weights)
    best = np.full(draws,np.inf)
    candidates = screen(v,n,ids,winner)
    for start in range(0,len(candidates),32):
        block = candidates[start:start+32]
        np.minimum(best,averages(v[:,:,block],n,weights).min(1),out=best)
    gain = best-averages(v[:,:,[idx]],n,weights)[:,0]
    tails = {str(f):.0125/f for f in (2,4,10,100,185,1000,51245)}
    return dict(nonpositive=int((gain<=0).sum()),minimum=float(gain.min()),resolution=1/draws,
                expected={k:q*draws for k,q in tails.items()},
                lower={k:float(np.quantile(gain,q)) if draws*q>=1 else None for k,q in tails.items()})


def intervals(sums,counts,ref,labels,individuals,groups,draws):
    # compare requires a contiguous fixed prefix. Preserve original tie order
    # inside every rival list while moving the fixed secondary into that prefix.
    k = len(individuals)
    j = labels.index(PAIR)
    order = np.r_[np.arange(k),j,np.arange(k,j),np.arange(j+1,len(labels))]
    moved = np.argsort(order)
    names = [labels[i] for i in order]
    rivals = {name:{key:moved[ids] for key,ids in g.items()} for name,g in groups.items()}
    v,n = sums[:,order][None],counts[None]
    comparisons = compare(v,n,names,k+1,rivals,draws,SEED,chunk=32)
    comparisons.update(compare(v[:,:,:k],n,individuals,k,{NET:{}},draws,SEED,chunk=32))
    rows = {name:{r['comparison']:r for r in entries} for name,entries in comparisons.items()}
    w = draws_for(len(counts),draws,SEED)
    omitted = averages(v,n,w[1:-draws])
    reference = (w @ ref)/(w @ counts)
    zero = averages(v[:,:,[names.index('688.zero')]],n,w)[:,0]
    rows['reference'] = {'688.zero':summary('reference','688.zero','688.zero',1,reference,zero,draws)}
    for name,lists in rivals.items():
        idx = names.index(name)
        chosen = averages(v[:,:,[idx]],n,w)[:,0]
        rows[name]['reference'] = summary(name,'reference','reference',1,chosen,reference,draws)
        for key,ids in lists.items():
            row = rows[name][key]
            winners = ids[omitted[:,ids].argmin(1)]
            row['omission_winners'] = [names[i] for i in winners]
            gain = omitted[np.arange(len(counts)),winners]-omitted[:,idx]
            np.testing.assert_allclose(gain,row['omissions'],rtol=0.,atol=1.e-12)
            if key in LEAD and row['gain']>0:
                row['search'] = search(v,n,ids,idx,names.index(row['winner']),w[-draws:])
                if row['search']['lower']['2'] is not None:
                    np.testing.assert_allclose(row['search']['lower']['2'],row['lower_98_75'],atol=1.e-12)
    return rows


def repeat(rows):
    return any(r['gain']>0 for model in (NOMINEE,PAIR) for key,r in rows[model].items()
               if key in (*LEAD,'refits','refits_all') or (model==NOMINEE and key=='profiles'))


def judge(runs,level):
    schedule = SIZES if repeat(runs['16384']) else SIZES[:1]
    require(list(runs)==list(map(str,schedule)),'Missing or unexpected resampling pass')
    checks = {}
    for key,trial in runs.items():
        for model,entries in trial.items():
            for name,row in entries.items():
                require(row['draws']==int(key) and row['omissions'] and row['model']==model
                        and row['comparison']==name,'Incomplete comparison')
                values = np.asarray([row['gain'],row['lower_'+level],*row['omissions']])
                checks.setdefault(model+'/'+name,[]).append(bool(np.isfinite(values).all() and min(values)>0))
    return {k:all(v) for k,v in checks.items() if len(v)==len(schedule)}


def release(folder,pin,signature,files):
    meta = receipt(folder/'issued.json',pin)
    require(all(meta.get(k)==v for k,v in signature.items()) and set(meta['files'])==set(files),
            'Changed release, provenance or file set')
    verify(folder,meta['files'])
    return meta


def validate_bank(packet,all_chrom,min_genes=10000,min_chrom=20):
    require(set(packet)=={'common','chromosome','groups','labels','predictions'},'Malformed packet')
    axis,chrom,p = packet['common'],packet['chromosome'],packet['predictions']
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and min_genes<=len(axis)<=len(all_chrom)
            and axis[0]>=0 and axis[-1]<len(all_chrom) and np.all(axis[1:]>axis[:-1])
            and len(np.unique(chrom))>=min_chrom and p.shape==(185,len(axis),3)
            and np.isfinite(p).all() and (p[METHODS.index('688.zero')]==0).all(),
            'Invalid support, forecasts or zero control')
    np.testing.assert_array_equal(packet['labels'],METHODS)
    np.testing.assert_array_equal(chrom,all_chrom[axis])
    np.testing.assert_array_equal(packet['groups'],profile.split.split_axis(chrom))
    for j in (1,2):
        np.testing.assert_array_equal(p[:115,:,0],p[:115,:,j])
    median,core,mixed,avg = (p[METHODS.index(key)] for key in
                              (NET,'regional_core','regional_mixed','profile_average'))
    np.testing.assert_allclose(avg,.5*median+.25*(core+mixed),rtol=2e-13,atol=2e-13)


def frozen(dest):
    from scripts import systems_redistribution_acquisition as acquire
    from scripts import systems_redistribution_forecast as issue
    for manifest,base in [('frozen.sha256',dest),('code.sha256',REPO)]:
        for line in (dest/manifest).read_text().splitlines():
            pin,key = line.split('  ',1)
            require(sha(safe(base,key))==pin,'Altered frozen member')
    require(sha(dest/'plan.md')==sha(REPO/'docs/repeat_systems_redistribution_assessment_plan.md')==PLAN
            and issue.ACQUISITION==acquire.PLAN and issue.METHODS==METHODS
            and issue.NOMINEE==NOMINEE and issue.PAIR==PAIR and issue.PANELS==PANELS,
            'Unregistered protocol')
    return {'79'+str(k):sha(dest.with_name('2026-12-18-systems-redistribution-'+part)/'frozen.sha256')
            for k,part in [(6,'acquisition'),(7,'forecast'),(8,'assessment')]}


def load(dest,acquisition,join):
    """Check all four forecast chains before opening either count matrix."""
    from scripts import systems_redistribution_acquisition as acquire
    from scripts import systems_redistribution_forecast as issue
    locks = frozen(dest)
    source = acquire.ROOT/'issued'
    root = dest.with_name('2026-12-18-systems-redistribution-forecast')/'predictions'
    signature = dict(study=797,plan=issue.PLAN,code=issue.stamp(),acquisition=acquisition,
                     methods=METHODS,nominee=NOMINEE,pair=PAIR,synthetic=False,
                     baseline=issue.EARLIER,overlay=issue.SPLIT_PIN)
    note = release(root,join,signature,[key+'/forecasts.npz' for key in PANELS])
    require(set(note['panels'])==set(PANELS),'Incomplete site release')
    all_chrom = np.asarray(atlas.reference().chromosome)
    axis,external = None,None
    for key,(_,q) in PANELS.items():
        normal_pressure()
        folder = root/key
        item = receipt(folder/'issued.json',note['panels'][key])
        require(all(item.get(k)==v for k,v in signature.items()) and item['panel']==key
                and item['files']['forecasts.npz']==note['files'][key+'/forecasts.npz']
                and item['files']['prior/issued.json']==item['prior'],'Unmatched forecast')
        verify(folder,item['files'])
        prior = receipt(folder/'prior/issued.json',item['prior'])
        require(prior['study']==792 and prior['methods']==METHODS[:173]
                and prior['lock']==issue.EARLIER and prior['q']==q,'Mismatched historical bank')
        with np.load(folder/'forecasts.npz') as submitted:
            packet = dict(submitted)
        validate_bank(packet,all_chrom)
        if axis is None:
            axis = packet['common']
            external = packet['predictions'][:115,:,0].copy()
        np.testing.assert_array_equal(axis,packet['common'])
        np.testing.assert_array_equal(external,packet['predictions'][:115,:,0])
        with np.load(folder/'prior/forecasts.npz') as previous:
            for field_name in ('common','chromosome','groups'):
                np.testing.assert_array_equal(previous[field_name],packet[field_name])
            np.testing.assert_array_equal(previous['labels'],METHODS[:173])
            np.testing.assert_array_equal(previous['predictions'],packet['predictions'][:173])
        del packet
    signature = dict(study=796,plan=acquire.PLAN,code=acquire.stamp(),synthetic=False,
                     lock=locks['796'],locks={k:locks[k] for k in ('797','798')})
    original = release(source,acquisition,signature,[s+'.npz' for s in SITES])
    assays = {}
    for site in SITES:
        with np.load(source/(site+'.npz')) as recorded:
            require(set(recorded)=={'common','raw'},'Unexpected assay packet')
            np.testing.assert_array_equal(recorded['common'],axis)
            raw = recorded['raw']
        issue.check(axis,raw)
        require(raw.dtype==np.float64 and raw.max()<2**53 and np.array_equal(raw,np.floor(raw)),
                'Invalid raw counts')
        assays[site] = raw
    return root,note,assays,original,locks


def panel(folder,key,packet,raw,q,labels,spec,groups):
    y,ref = targets(raw,packet['groups'],q)
    p = packet['predictions']
    v,n,r,order = totals(y,ref,p,packet['chromosome'],spec)
    sums = v.mean(0)
    omitted = np.stack([np.delete(sums,j,axis=0).sum(0)/(n.sum()-n[j]) for j in range(len(n))])
    rotations = v.sum(1)/n.sum()
    dropped = np.stack([np.delete(rotations,j,axis=0).mean(0) for j in range(3)])
    path = folder/(key+'.npz')
    with path.open('xb') as out:
        np.savez_compressed(out,chromosomes=order,counts=n,rotation_sums=v,reference=r,
                            points=sums.sum(0)/n.sum(),omissions=omitted,
                            rotation_points=rotations,drop_rotation=dropped)
    output = dict(totals=sha(path),chromosomes=order,genes=len(y),q=q,serial={})
    for name in (NOMINEE,PAIR):
        for group in LEAD:
            delta = sums[:,groups[name][group]]-sums[:,[labels.index(name)]]
            output['serial'][name+'/'+group] = profile.oxygen.sensitivity(delta,n,.05/(798*799*4))
    candidates = dict(zip(METHODS,p,strict=True))
    candidates[PAIR] = .5*(candidates['regional_core']+candidates['regional_mixed'])
    candidates['reference'] = ref
    for endpoint,ids in [('all',[0,1,2]),('omit1',[0]),('omit2',[1]),('omit3',[2])]:
        normal_pressure()
        runs,metrics = {},{}
        for label,estimate in candidates.items():
            a,b = y[:,ids],estimate[:,ids]
            metrics[label] = dict(diagnostics(a,b),sign_agreement=float((np.sign(a)==np.sign(b)).mean()))
        for draws in SIZES:
            normal_pressure()
            rows = intervals(v[ids].mean(0),n,r[ids].mean(0),labels,METHODS,groups,draws)
            runs[str(draws)] = rows
            if not repeat(rows):
                break
        decisions = {level:judge(runs,level) for level in ('97_5','98_75')}
        output[endpoint] = dict(runs=runs,metrics=metrics,decisions=decisions)
        print(key,endpoint,list(runs),flush=True)
    return output


def decisions(panels):
    require(set(panels)==set(PANELS),'Both sites and scales required')
    result = {}
    for setting in ('primary','sensitivity'):
        def joint(endpoints,level):
            flags = [panels[s+'_'+setting][e]['decisions'][level] for s in SITES for e in endpoints]
            return {k:all(item[k] for item in flags) for k in sorted(set.intersection(*map(set,flags)))}
        levels = ('97_5','98_75')
        full = {k:joint(['all'],k) for k in levels}
        omitted = {k:joint(['omit1','omit2','omit3'],k) for k in levels}
        main = [NOMINEE+'/'+k for k in LEAD]
        secondary = full['98_75'][PAIR+'/unrestricted']
        result[setting] = dict(full=full,all_omitted=omitted,secondary=secondary,
                               success=all(full['97_5'][k] for k in main),
                               simultaneous=secondary and all(full['98_75'][k] for k in main))
    return result


def assess(dest,acquisition,join):
    labels,spec,groups = field()
    root,note,assays,original,locks = load(dest,acquisition,join)
    folder = dest/'scores'
    folder.mkdir()
    report = dict(study=798,plan=PLAN,acquisition=acquisition,forecast=join,locks=locks,
                  files=original['files'],issued=note['panels'],nominee=NOMINEE,pair=PAIR,
                  names=METHODS,labels=labels,seed=SEED,panels={},
                  groups={m:{k:ids.tolist() for k,ids in g.items()} for m,g in groups.items()})
    for key,(site,q) in PANELS.items():
        normal_pressure()
        path = root/key/'forecasts.npz'
        require(sha(path)==note['files'][key+'/forecasts.npz'],'Forecast changed after verification')
        with np.load(path) as packet:
            report['panels'][key] = panel(folder,key,packet,assays[site],q,labels,spec,groups)
    report['decisions'] = decisions(report['panels'])
    require(frozen(dest)==locks,'Freeze changed during assessment')
    path = folder/'comparisons.json.gz'
    with path.open('xb') as out,gzip.GzipFile(fileobj=out,mode='wb',mtime=0) as stream:
        stream.write(json.dumps(report,separators=(',',':'),allow_nan=False).encode())
    print('Complete',sha(path),flush=True)


if __name__=='__main__':
    assess(Path(sys.argv[1]).resolve(),*sys.argv[2:])
