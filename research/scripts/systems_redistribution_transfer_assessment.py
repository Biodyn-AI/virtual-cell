"""Study 823. Supplemental control-only contest with matched atlas inputs."""
import gzip
import json
import sys

import numpy as np

from scripts import systems_redistribution_blind_assessment as blind
from scripts import systems_redistribution_external_assessment as external
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell.systems_field import build_field

PLAN='docs/systems_redistribution_transfer_assessment_plan.md'
PLAN_PIN='18f0abd4304a86e699cf698c599ab83845b13b8625ff5aabd8a3b5900a3acb58'
PREFIX='2026-12-18-systems-redistribution-transfer-'
BLIND_LOCK='7289e86e3a69b23ee57d947433359d06b885ac2661f0b98f3cff0b15738d9bd3'
ROOT=BASE/(PREFIX+'assessment')
ATLAS=['atlas_'+s+'_'+k for s in ('pooled','domain','source') for k in ('ridge','boost','flat')]
ATLAS+=['atlas_'+s+'_mean' for s in ('pooled','domain','source')]
TRANSPORT=['transfer_reliability','transfer_context','transfer_uniform','transfer_no_atlas',
           'transfer_no_sequence','transfer_assay','transfer_permuted','transfer_unscaled']
NOMINEES=(*blind.NOMINEES,TRANSPORT[0])
METHODS=blind.METHODS+ATLAS+TRANSPORT
DECISION='99_583333'
LEVELS=(*external.LEVELS,DECISION)
ALPHA=.05/24
LEAD=blind.LEAD


def field():
    labels,spec=build_field(METHODS)
    a,b=np.array([p[:2] for p in spec]).T
    same=a==b
    earlier=np.isin(METHODS,blind.MATCHED)
    matched=(a>=159)&(b<171)
    groups={}
    for m in NOMINEES:
        j=labels.index(m)
        own=(a==j)|(b==j)
        other=np.arange(len(spec))!=j
        masks=dict(unrestricted=other,field=~own,own_pairs=own&~same,singles=same,pairs=~same,
                   controls=b<149,external=b<115,earlier_matched=earlier[a]&earlier[b],
                   previous=b<159,matched=matched,matched_single=matched&same)
        groups[m]={k:np.flatnonzero(mask&other) for k,mask in masks.items()}
        require(len(labels)==47972 and len(groups[m]['matched'])==210,'Changed contest')
    return labels,spec,groups


def summary(model,key,winner,n,own,rival,draws):
    gain=rival-own
    rel=np.divide(100*gain,rival,out=np.full_like(gain,np.nan),where=rival>0.)
    row=dict(model=model,comparison=key,winner=winner,rivals=n,draws=draws,loss=float(own[0]),
             rival_loss=float(rival[0]),gain=float(gain[0]),gain_pct=float(rel[0]) if rival[0]>0 else None,
             omissions=gain[1:-draws].tolist(),undefined=int((rival[-draws:]==0).sum()))
    for suffix,column in [('',gain),('_pct',rel)]:
        tails=np.quantile(column[-draws:],[.025,.975,.0125,.9875,.00625,.99375,.003125,.996875,
                                          ALPHA,1-ALPHA])
        for level,pair in zip(LEVELS,tails.reshape(5,2),strict=True):
            for side,value in zip(('lower','upper'),pair,strict=True):
                row[side+suffix+'_'+level]=float(value) if np.isfinite(value) else None
    if key in LEAD and gain[0]>0:
        values=gain[-draws:]
        lower={str(k):float(np.quantile(values,ALPHA/k)) if ALPHA*draws/k>=1 else None
               for k in (2,4,10,100,179,1000,47972)}
        row['search']=dict(nonpositive=int(np.count_nonzero(values<=0)),minimum=float(values.min()),
                           resolution=1/draws,lower=lower,expected={k:ALPHA*draws/int(k) for k in lower})
    return row


def compare(x,n,ref,labels,individuals,groups,draws):
    """Share minimization across repeats of an identical set of plausible rivals."""
    w=external.draws_for(len(n),draws,689)
    denom=w@n
    full=(w[:len(n)+1]@x)/denom[:len(n)+1,None]
    roster={}
    fixed=set(range(individuals))
    best={}
    keep=np.zeros(len(labels),bool)
    keep[:individuals]=True
    for m,opponents in groups.items():
        for k,ids in opponents.items():
            choice=ids[full[:,ids].argmin(1)]
            fixed.add(int(choice[0]))
            # A strict loss on every chromosome prevents a rival winning any draw.
            margin=(x[:,ids]-x[:,choice[:1]])/n[:,None]
            active=ids[margin.min(0)<=1.e-10]
            keep[active]=True
            index=tuple(active)
            if index not in best:
                best[index]=np.full(len(w),np.inf)
            roster[m,k]=(choice,index)
    ids=np.flatnonzero(keep)
    masks={index:np.isin(ids,index) for index in best}
    costs={'reference':w@ref/denom}
    for lo in range(0,len(ids),64):
        part=slice(lo,lo+64)
        block=np.asfortranarray((w@x[:,ids[part]])/denom[:,None])
        for j,i in enumerate(ids[part]):
            if i in fixed:
                costs[labels[i]]=block[:,j].copy()
        for index,minimum in best.items():
            valid=masks[index][part]
            if valid.any():
                subset=block if valid.all() else block[:,valid]
                np.minimum(minimum,subset.min(1),out=minimum)
    rows={m:{v:summary(m,v,v,1,costs[m],r,draws) for v,r in costs.items() if m!=v}
          for m in NOMINEES}
    for (m,k),(choice,index) in roster.items():
        rival=best[index]
        np.testing.assert_allclose(rival[:len(choice)],full[np.arange(len(choice)),choice],
                                   rtol=0.,atol=2.e-13)
        row=summary(m,k,labels[choice[0]],len(groups[m][k]),costs[m],rival,draws)
        row['omission_winners']=[labels[i] for i in choice[1:]]
        row['retained']=len(index)
        rows[m][k]=row
    rows['reference']={'688.zero':summary('reference','688.zero','688.zero',1,costs['reference'],
                                        costs['688.zero'],draws)}
    return rows


def decision(experiment,by_site):
    require(set(by_site)==set(external.SITES[experiment]),'Incomplete experiment')
    return {m:all(by_site[s][DECISION][m][k] for s in external.INDEPENDENT[experiment] for k in LEAD)
            for m in NOMINEES}


def repeat(rows):
    return any(rows[m][k]['gain']>0 for m in NOMINEES for k in LEAD)


def judge(runs,sizes):
    expected=sizes if repeat(runs[str(sizes[0])]) else sizes[:1]
    require(list(runs)==list(map(str,expected)),'Unscheduled or missing run')
    results={level:{} for level in LEVELS}
    for m in (*NOMINEES,'reference'):
        shared=set.intersection(*(set(r[m]) for r in runs.values()))
        for level in LEVELS:
            results[level][m]={k:all(min(r[m][k]['gain'],r[m][k]['lower_'+level],*r[m][k]['omissions'])>0
                                    for r in runs.values()) for k in sorted(shared)}
    return results


def extend(original,atlas,transfer):
    require(original['predictions'].shape[0]==159,'Wrong original bank size')
    for packet,methods in ((atlas,ATLAS),(transfer,TRANSPORT)):
        require(set(packet)==set(original)|{'labels'},'Unknown forecast fields')
        for k in ('common','chromosome','groups'):
            np.testing.assert_array_equal(packet[k],original[k])
        np.testing.assert_array_equal(packet['labels'],methods)
        p=packet['predictions']
        require(p.shape==(len(methods),*original['predictions'].shape[1:]) and np.isfinite(p).all(),
                'Invalid additional forecasts')
    bank=np.concatenate([p['predictions'] for p in (original,atlas,transfer)])
    return dict(original,predictions=bank)


def base_registry(registry):
    names=('transfer_controls','transfer_model')
    require(all(set(names)<=set(pins) and all(isinstance(pins[k],str) and len(pins[k])==64 and
                set(pins[k])<=set('0123456789abcdef') for k in names) for pins in registry.values()),
            'Additional releases required for both pairs')
    base={task:{k:v for k,v in pins.items() if k not in names} for task,pins in registry.items()}
    blind.check_pins(base)
    return base


def additional(experiment,pins,locks):
    packets=[]
    for number,kind,methods in ((821,'controls',ATLAS),(822,'model',TRANSPORT)):
        source=BASE/(PREFIX+kind)/experiment/'predictions'
        key='transfer_'+kind
        note=receipt(source/'issued.json',pins[key])
        signature=dict(study=number,experiment=experiment,methods=methods,synthetic=False,
                       lock=locks[key],inputs=pins['inputs'])
        blind.inventory(source,note,signature,[k+'/forecasts.npz' for k in external.panels(experiment)])
        packets.append((source,note['files']))
    return packets


def read_extra(packets,key):
    result=[]
    member=key+'/forecasts.npz'
    for folder,files in packets:
        with np.load(external.prior.old.checked(folder/member,files[member])) as bank:
            result.append(dict(bank))
    return result


def endpoint(y,p,ref,sums,n,r,labels,spec,groups,sizes):
    runs={}
    for draws in sizes:
        normal_pressure()
        values=compare(sums,n,r,labels,len(p),groups,draws)
        runs[str(draws)]=values
        if not repeat(values):
            break
    point=sums.sum(0)/n.sum()
    rank=blind.ranks(point)
    selected=set(range(len(p)))|{labels.index(values[m][k]['winner']) for m in NOMINEES for k in groups[m]}
    ids=sorted(selected)
    metrics={}
    for j,row in zip(ids,blind.descriptors(y,p,[spec[i] for i in ids]),strict=True):
        np.testing.assert_allclose(row['mae'],point[j],rtol=0.,atol=2.e-12)
        row['rank']=int(rank[j])
        metrics[labels[j]]=row
    metrics['reference']=blind.describe(y.ravel(),ref.reshape(1,-1))[0]
    return dict(runs=runs,metrics=metrics,decisions=judge(runs,sizes)),rank


def panel(folder,key,packet,raw,q,labels,spec,groups,sizes=(16384,65536)):
    y,ref=external.targets(raw,packet['groups'],q)
    p,chrom=packet['predictions'],packet['chromosome']
    order,n=np.unique(chrom,return_counts=True)
    v=external.prior.rotation_sums(y,p,chrom,spec,[np.arange(len(spec))],[0])
    r=np.stack([np.abs(y[chrom==c]-ref[chrom==c]).sum(0) for c in order],axis=1)
    block=external.prior.loss_packet(v,order,n)
    out=dict(genes=len(y),chromosomes=order.tolist(),q=q,serial={})
    for m in NOMINEES:
        for comparison in LEAD:
            ids=groups[m][comparison]
            z=block['sums']
            out['serial'][m+'/'+comparison]=external.core.profile.oxygen.sensitivity(
                z[:,ids]-z[:,[labels.index(m)]],n,.05/(823*824*12))
    endpoints={'all':tuple(range(len(v)))}
    endpoints.update({k.replace('single','omit'):idx for k,idx in external.prior.rotation_indices(len(v)).items()})
    cache={}
    for label,idx in endpoints.items():
        normal_pressure()
        if idx not in cache:
            cache[idx]=endpoint(y[:,idx],p[:,:,idx],ref[:,idx],v[list(idx)].mean(0),n,
                                r[list(idx)].mean(0),labels,spec,groups,sizes)
            print(key,label,list(cache[idx][0]['runs']),flush=True)
        out[label],block[label+'_rank']=cache[idx]
    path=folder/(key+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,**block,reference=r)
    out['totals']=sha(path)
    return out


def locked(lock):
    require(sha(REPO/PLAN)==sha(ROOT/'plan.md')==PLAN_PIN and external.manifest(ROOT)==lock,
            'Supplemental assessment freeze mismatch')
    return dict(blind.locked(BLIND_LOCK),transfer_controls=external.manifest(BASE/(PREFIX+'controls')),
                transfer_model=external.manifest(BASE/(PREFIX+'model')))


def prepare(experiment,registry,locks):
    """Authenticate the expanded banks across both pairs before the original scoring gate."""
    base=base_registry(registry)
    extras={task:additional(task,pins,locks) for task,pins in registry.items()}
    atlas=np.asarray(external.core.atlas.reference().chromosome)
    for task,pins in base.items():
        ledger=blind.releases(task,pins,locks)
        for key in external.panels(task):
            normal_pressure()
            original=blind.join_bank(*blind.forecasts(task,key,ledger),atlas)
            extend(original,*read_extra(extras[task],key))
            del original
    records,assays,atlas=blind.prepare(experiment,base,locks)
    return records,extras[experiment],assays,atlas


def assess(experiment,registry,lock):
    require(experiment in external.SITES,'Unknown experiment')
    locks=locked(lock)
    records,extras,assays,atlas=prepare(experiment,registry,locks)
    labels,spec,groups=field()
    dest=ROOT/experiment/'scores'
    dest.mkdir(parents=True)
    results={}
    for key,(site,q) in external.panels(experiment).items():
        normal_pressure()
        original=blind.join_bank(*blind.forecasts(experiment,key,records),atlas)
        bank=extend(original,*read_extra(extras,key))
        del original
        group=panel(dest,key,bank,assays[site],q,labels,spec,groups)
        write(dest/(key+'.json'),group)
        results[key]=group
        del bank
    decisions={}
    for scale in ('primary','sensitivity'):
        by_site={s:results[s+'_'+scale]['all']['decisions'] for s in external.SITES[experiment]}
        decisions[scale]=decision(experiment,by_site)
    report=dict(study=823,plan=PLAN_PIN,experiment=experiment,registry=registry,lock=lock,
                locks=locks,nominees=NOMINEES,names=METHODS,labels=labels,panels=results,
                decisions=decisions,seed=689,decision_level=DECISION,tail=ALPHA,
                groups={m:{k:ids.tolist() for k,ids in g.items()} for m,g in groups.items()})
    require(locked(lock)==locks,'Changed release freezes')
    path=dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    return sha(path)


if __name__=='__main__':
    print(assess(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3]),flush=True)
