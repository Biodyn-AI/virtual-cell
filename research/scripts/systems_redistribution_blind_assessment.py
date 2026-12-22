"""Study 819. Assess frozen control-only RNA forecasts without training on new outcomes."""
import gzip
import json
import sys

import numpy as np
from scipy.stats import rankdata

from scripts import systems_redistribution_external_assessment as external
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, verify, write
from vhcell.systems_field import build_field

PLAN='docs/systems_redistribution_blind_assessment_plan.md'
PLAN_PIN='2d4a30129dff12e529b045f6cee4ab4a15403cf17eb7d3d1fe2f9fa64cecaf74'
PREFIX='2026-12-18-systems-redistribution-blind-'
ROOT=BASE/(PREFIX+'assessment')


def describe(y,p):
    require(y.ndim==1 and p.ndim==2 and len(y)==p.shape[1] and np.isfinite(y).all()
            and np.isfinite(p).all(),'Invalid signed observations')

    def correlation(a,b):
        u,v=a-a.mean(),b-b.mean()
        norm=np.linalg.norm(u)*np.linalg.norm(v)
        return float(np.clip((u@v)/norm,-1,1)) if norm>0 and np.ptp(a) and np.ptp(b) else None

    ranked=rankdata(y)
    rows=[]
    for estimate in p:
        delta=estimate-y
        agree=np.sign(y)==np.sign(estimate)
        rows.append(dict(observations=len(y),mae=float(np.abs(delta).mean()),bias=float(delta.mean()),
                         mse=float(np.square(delta).mean()),pearson=correlation(y,estimate),
                         spearman=correlation(ranked,rankdata(estimate)),sign_agreement=float(agree.mean()),
                         sign_nonzero=float(agree[y!=0].mean()) if (y!=0).any() else None))
    return rows


def descriptors(y,p,spec):
    """Call on individuals and selected group winners only."""
    rows=[]
    for j in range(0,len(spec),16):
        block=np.stack([(w*p[a]+(1-w)*p[b]).ravel() for a,b,w in spec[j:j+16]])
        rows.extend(describe(y.ravel(),block))
    for rank,i in enumerate(sorted(range(len(rows)),key=lambda i:rows[i]['mae']),1):
        rows[i]['rank']=rank
    return rows


PRIMARY='transport_median'
SECONDARY='transport_shrunk'
NOMINEES=(PRIMARY,SECONDARY)
LEAD=('unrestricted','field')
TRANSFER=['serum_Trento','serum_Karolinska','oxygen_Barcelona','oxygen_Karolinska',
          'drug_Colorado','drug_Karolinska','all_mean','all_median','domain_mean','domain_median']
REGRESSORS=['pooled_ridge','pooled_boost','domain_ridge','domain_boost']
CONTROLS=external.METHODS[:115]+[k+'.'+site for k in ('observed','profile_average','four_adjustment')
                                for site in TRANSFER]+REGRESSORS
MODELS=[PRIMARY,'transport_matched','transport_all','transport_no_atlas','transport_no_sequence',
        'transport_assay','transport_flat','transport_gap',SECONDARY,'transport_joint']
MATCHED=REGRESSORS+['transport_flat']
METHODS=CONTROLS+MODELS


def field():
    names,spec=build_field(METHODS)
    a,b=np.array([s[:2] for s in spec]).T
    same=a==b
    matched=np.isin(METHODS,MATCHED)
    groups={}
    for m in NOMINEES:
        j=names.index(m)
        own=(a==j)|(b==j)
        other=np.arange(len(names))!=j
        masks=dict(unrestricted=other,field=~own,own_pairs=own&~same,singles=same,pairs=~same,
                   controls=b<149,external=b<115,matched=matched[a]&matched[b])
        groups[m]={k:np.flatnonzero(mask&other) for k,mask in masks.items()}
        require(len(names)==37842 and len(groups[m]['matched'])==35,'Incorrect competition')
    return names,spec,groups


def ranks(mae):
    order=np.argsort(mae,kind='stable')
    rank=np.empty(len(mae),dtype=np.int32)
    rank[order]=np.arange(1,len(mae)+1)
    return rank


def compare(sums,n,ref,labels,individuals,groups,draws):
    rows=external.compare(sums,n,ref,labels,individuals,groups,draws,focus=NOMINEES)
    # Study 813 has different nominee names and a different field size. Rebuild the
    # positive-tail diagnostic for this task with its own prespecified probabilities.
    w=external.draws_for(len(n),draws,689)[-draws:]
    denom=w@n
    for m in NOMINEES:
        alpha=.00625 if m==PRIMARY else .003125
        for key in LEAD:
            row=rows[m][key]
            if row['gain']<=0:
                continue
            ids=groups[m][key]
            leader=labels.index(row['winner'])
            retained=ids[((sums[:,ids]-sums[:,[leader]])/n[:,None]).min(0)<=1.e-10]
            best=np.full(draws,np.inf)
            for start in range(0,len(retained),64):
                block=sums[:,retained[start:start+64]]
                best=np.minimum(best,(w@block).min(1))
            delta=best/denom-(w@sums[:,labels.index(m)])/denom
            np.testing.assert_allclose(np.quantile(delta,alpha),
                row['lower_98_75' if m==PRIMARY else 'lower_99_375'],atol=2.e-13,rtol=0.)
            lower={str(k):float(np.quantile(delta,alpha/k)) if alpha*draws/k>=1 else None
                   for k in (2,4,10,100,159,1000,37842)}
            row['search']=dict(nonpositive=int((delta<=0).sum()),minimum=float(delta.min()),
                               resolution=1/draws,lower=lower,expected={k:alpha*draws/int(k) for k in lower})
    return rows


def decision(experiment,by_site):
    require(set(by_site)==set(external.SITES[experiment]),'Incomplete experiment')
    def passed(model,level):
        return all(by_site[s][level][model][k] for s in external.INDEPENDENT[experiment] for k in LEAD)
    return dict(primary=passed(PRIMARY,'98_75'),secondary=passed(SECONDARY,'99_375'),
                simultaneous=all(passed(m,'99_375') for m in NOMINEES))


def repeat(rows):
    return any(rows[m][k]['gain']>0 for m in NOMINEES for k in LEAD)


def judge(runs,sizes):
    expected=sizes if repeat(runs[str(sizes[0])]) else sizes[:1]
    require(list(runs)==list(map(str,expected)),'Unscheduled or missing run')
    return {level:{m:{k:all(min(r[m][k]['gain'],r[m][k]['lower_'+level],*r[m][k]['omissions'])>0
                    for r in runs.values()) for k in sorted(set.intersection(*(set(r[m]) for r in runs.values())))}
                    for m in [*NOMINEES,'reference']} for level in external.LEVELS}


def valid_counts(values):
    return values.dtype.kind in 'iuf' and np.isfinite(values).all() and (values>=0).all() and (
        values<2**53).all() and np.array_equal(values,np.floor(values))


def join_bank(refs,controls,model,atlas,min_genes=10000,min_chrom=20):
    fields=('common','chromosome','groups')
    axis,chrom,folds=(refs[0][k] for k in fields)
    n,r=len(axis),len(refs)
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and r in (2,3) and min_genes<=n<=len(atlas)
            and axis[0]>=0 and axis[-1]<len(atlas) and np.all(axis[1:]>axis[:-1])
            and len(np.unique(chrom))>=min_chrom,'Insufficient or invalid coding support')
    np.testing.assert_array_equal(chrom,atlas[axis])
    np.testing.assert_array_equal(folds,external.core.profile.split.split_axis(chrom))
    for ref in refs:
        require(set(ref)==set(fields)|{'pair'} and ref['pair'].shape==(n,2) and valid_counts(ref['pair']),
                'Unrecognized control reference')
    for item in [*refs,controls,model]:
        for k in fields:
            np.testing.assert_array_equal(refs[0][k],item[k])
    for packet,methods in [(controls,CONTROLS),(model,MODELS)]:
        np.testing.assert_array_equal(packet['labels'],methods)
        p=packet['predictions']
        require(set(packet)==set(fields)|{'labels','predictions'} and p.shape==(len(methods),n,r)
                and np.isfinite(p).all(),'Incomplete forecast bank')
    estimates=np.concatenate([controls['predictions'],model['predictions']])
    require(not estimates[METHODS.index('688.zero')].any(),'Nonzero null control')
    for j in range(1,r):
        np.testing.assert_array_equal(estimates[:115,:,0],estimates[:115,:,j])
    return dict(common=axis,chromosome=chrom,groups=folds,predictions=estimates)


def original(packet,raw,refs):
    require(raw.shape==(len(packet['common']),2,2,len(refs)) and valid_counts(raw),'Invalid count data')
    for j,ref in enumerate(refs):
        np.testing.assert_array_equal(raw[:,0,:,j],ref['pair'])


def check_pins(registry):
    require(set(registry)==set(external.SITES),'Both pairs must be sealed before scoring')
    for pins in registry.values():
        require(set(pins)=={'inputs','acquisition','controls','model'}
                and all(isinstance(v,str) and len(v)==64 and set(v)<=set('0123456789abcdef')
                        for v in pins.values()),'Both sets of controls and predictions are required')


def inventory(root,note,identity,members):
    require(all(note.get(k)==v for k,v in identity.items()) and set(members)<=set(note['files']),
            'Unmatched issue or absent packet')
    verify(root,note['files'])


def endpoint(y,p,ref,sums,n,r,labels,spec,groups,sizes):
    runs={}
    for draws in sizes:
        normal_pressure()
        values=compare(sums,n,r,labels,len(p),groups,draws)
        runs[str(draws)]=values
        if not repeat(values):
            break
    order=sums.sum(0)/n.sum()
    rank=ranks(order)
    selected=set(range(len(p)))|{labels.index(values[m][k]['winner']) for m in NOMINEES for k in groups[m]}
    ids=sorted(selected)
    metrics={}
    for j,row in zip(ids,descriptors(y,p,[spec[i] for i in ids]),strict=True):
        np.testing.assert_allclose(row['mae'],order[j],rtol=0.,atol=2.e-12)
        row['rank']=int(rank[j])
        metrics[labels[j]]=row
    metrics['reference']=describe(y.ravel(),ref.reshape(1,-1))[0]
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
                z[:,ids]-z[:,[labels.index(m)]],n,.05/(819*820*8))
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


def releases(experiment,pins,locks):
    task=external.SITES[experiment]
    ledger={}
    for key,number,methods in [('inputs',816,None),('controls',817,CONTROLS),('model',818,MODELS)]:
        source=BASE/(PREFIX+key)/experiment/('issued' if key=='inputs' else 'predictions')
        note=receipt(source/'issued.json',pins[key])
        identity=dict(study=number,experiment=experiment,synthetic=False)
        if key=='inputs':
            identity.update(acquisition=pins['acquisition'],sites=task)
            if 'lock' in note:
                identity.update(lock=locks[key])
            expected=[f'{site}_{i}.npz' for site,r in task.items() for i in range(r)]
        else:
            identity.update(methods=methods,inputs=pins['inputs'],lock=locks[key])
            expected=[k+'/forecasts.npz' for k in external.panels(experiment)]
        inventory(source,note,identity,expected)
        ledger[key]=source,note['files']
    return ledger


def forecasts(experiment,key,records):
    def packet(kind,name):
        folder,hashes=records[kind]
        with np.load(external.prior.old.checked(folder/name,hashes[name])) as z:
            return dict(z)
    site,_=external.panels(experiment)[key]
    refs=[packet('inputs',f'{site}_{j}.npz') for j in range(external.SITES[experiment][site])]
    return refs,packet('controls',key+'/forecasts.npz'),packet('model',key+'/forecasts.npz')


def locked(lock):
    require(sha(REPO/PLAN)==sha(ROOT/'plan.md')==PLAN_PIN and external.manifest(ROOT)==lock,
            'Assessment freeze mismatch')
    return {key:external.manifest(BASE/(PREFIX+key)) for key in ('inputs','controls','model')}


def prepare(experiment,registry,locks):
    """Authenticate and check every prediction in both tasks before reading the requested targets."""
    check_pins(registry)
    atlas=np.asarray(external.core.atlas.reference().chromosome)
    ledgers={task:releases(task,pins,locks) for task,pins in registry.items()}
    for task,ledger in ledgers.items():
        axis=None
        for key in external.panels(task):
            normal_pressure()
            packet=join_bank(*forecasts(task,key,ledger),atlas)
            if axis is None:
                axis=packet['common']
                transferred=packet['predictions'][:115,:,0].copy()
            np.testing.assert_array_equal(axis,packet['common'])
            np.testing.assert_array_equal(transferred,packet['predictions'][:115,:,0])
            del packet
    # Only the selected task is opened here. Treatment counts never enter forecasting.
    acquisition=BASE/(external.PREFIX+experiment)
    source=acquisition/'issued'
    note=receipt(source/'issued.json',registry[experiment]['acquisition'])
    identity=dict(study={'drug':811,'state':814}[experiment],synthetic=False,
                  lock=sha(acquisition/'frozen.sha256'))
    inventory(source,note,identity,[s+'.npz' for s in external.SITES[experiment]])
    records=ledgers[experiment]
    assays={}
    for site in external.SITES[experiment]:
        refs,control,model=forecasts(experiment,site+'_primary',records)
        packet=join_bank(refs,control,model,atlas)
        with np.load(source/(site+'.npz')) as recorded:
            require(set(recorded.files)=={'common','raw'},'Unrecognized original assay')
            np.testing.assert_array_equal(recorded['common'],packet['common'])
            raw=recorded['raw']
        original(packet,raw,refs)
        assays[site]=raw
        del packet,control,model
    return records,assays,atlas


def assess(experiment,registry,lock):
    require(experiment in external.SITES,'Unknown experiment')
    locks=locked(lock)
    records,assays,atlas=prepare(experiment,registry,locks)
    labels,spec,groups=field()
    dest=ROOT/experiment/'scores'
    dest.mkdir(parents=True)
    results={}
    for key,(site,q) in external.panels(experiment).items():
        normal_pressure()
        bank=join_bank(*forecasts(experiment,key,records),atlas)
        group=panel(dest,key,bank,assays[site],q,labels,spec,groups)
        write(dest/(key+'.json'),group)
        results[key]=group
        del bank
    decisions={}
    for scale in ('primary','sensitivity'):
        by_site={s:results[s+'_'+scale]['all']['decisions'] for s in external.SITES[experiment]}
        decisions[scale]=decision(experiment,by_site)
    report=dict(study=819,plan=PLAN_PIN,experiment=experiment,registry=registry,lock=lock,
                locks=locks,nominee=PRIMARY,secondary=SECONDARY,names=METHODS,labels=labels,
                panels=results,decisions=decisions,seed=689,
                groups={m:{k:ids.tolist() for k,ids in g.items()} for m,g in groups.items()})
    require(locked(lock)==locks,'Changed release freezes')
    path=dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    return sha(path)


if __name__=='__main__':
    print(assess(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3]),flush=True)
