"""Study 803. Fixed substitutions in previously evaluated redistribution forecasts."""
import gzip
import json
import sys
import time
import subprocess

import numpy as np

from scripts.systems_serum_reader import BASE, REPO, receipt, require
from vhcell.systems_field import build_field
from vhcell.systems_source_field import draws_for, summary


PLAN='docs/systems_redistribution_components_plan.md'
PLAN_PIN='cee34a3844473bae65e10c7ffa1e949396609b42533930878f9eb9d72f76ab76'
ROOT=BASE/'2026-12-18-systems-redistribution-components'
ANCHOR='profile_average'
CONSENSUS='profile_consensus'
INPUTS=(ANCHOR,CONSENSUS,'regional_core','regional_mixed','profile_median','regional','regional_convex')
PRESENT={ANCHOR:ANCHOR,CONSENSUS:CONSENSUS,'half_mixed':'50%:regional_mixed+profile_median',
         'half_core':'50%:regional_core+profile_median'}
SITES={'serum':('Trento','Karolinska'),'oxygen':('Barcelona','Karolinska'),'drug':('Colorado','Karolinska')}
ACQUISITIONS={'serum':'cdf2dc2f0f98e249d8f9f60353371938234deab65f07c1bad874831d34f3e9b4',
              'oxygen':'a4d5cc9e8220bbbdc62311987cc3d23cbaa19739e4ff4c140d3562abc8b2d8e3',
              'drug':'b410cacff6be787efa964e2b430c9c3e365ec7b477c77a2cbf08dc53d5d7ba76'}
ISSUES={793:'3d5868281bc1a4a2d37cfc596c0868cddf70726aa685b87c320fbcfa78cd42d4',
        797:'550d2245a9b8d54094ce241a7097d86391ff2d16f55f43be78031e61ac3b5917'}
SCORES={794:'6e885dd993f771deb38b6b20fd66ae4ed3c2799e34bbefe0ec706f163070efcd',
        798:'00e0448845981d27ce2c24f160a48db28c475ed1b25417025a3a15549037258a'}


def mixtures(bank):
    p,c,m,r,v=(bank[k] for k in ('profile_median','regional_core','regional_mixed','regional','regional_convex'))
    np.testing.assert_allclose(bank[ANCHOR],p/2+(m+c)/4,rtol=0.,atol=1.e-13)
    return dict(profile_average=bank[ANCHOR],equal_thirds=(p+m+c)/3,
                half_mixed=(p+m)/2,half_core=(p+c)/2,swap_regional=p/2+(m+r)/4,
                swap_convex=p/2+(m+v)/4,profile_consensus=bank[CONSENSUS])


def targets(raw,folds,q):
    require(set(folds)==set(range(4)) and raw.shape==(len(folds),2,2,raw.shape[-1])
            and raw.shape[-1] in (2,3,4) and q in (.1,1.),'Invalid panel')
    y=np.empty((len(raw),raw.shape[-1]))
    for fold in range(4):
        test=folds==fold
        scale=np.nanmedian(np.where(raw[~test]>0,raw[~test],np.nan),axis=0)
        levels=np.log2(1+raw[test]/(q*scale))
        delta=levels[:,1]-levels[:,0]
        for j in range(y.shape[1]):
            other=np.delete(delta,j,axis=2).mean(2)
            y[test,j]=other[:,1]-other[:,0]
    require(np.isfinite(y).all(),'Incomplete target')
    return y


def best(x,n,w,omitted):
    """Minimize over a shared remainder, then reintroduce all but each candidate itself."""
    fixed=sorted({i for i in omitted.values() if i is not None})
    remainder=np.delete(np.arange(x.shape[1]),fixed)
    leader=remainder[x[:,remainder].sum(0).argmin()]
    # A strict loss on every chromosome prevents a model beating this common rival.
    margin=(x[:,remainder]-x[:,[leader]])/n[:,None]
    active=remainder[margin.min(0)<=1.e-10]
    minimum=np.full(len(w),np.inf)
    winner=np.full(len(w),-1)
    for begin in range(0,len(active),64):
        block=active[begin:begin+64]
        table=w@x[:,block]
        pos=table.argmin(1)
        low=table[np.arange(len(w)),pos]
        keep=low<minimum
        minimum[keep]=low[keep]
        winner[keep]=block[pos[keep]]
    denom=w@n
    # Scalar products for the four eligible in-bank entries use the same draws.
    restored={i:w@x[:,i] for i in fixed}
    output={}
    for key,excluded in omitted.items():
        low,idx=minimum.copy(),winner.copy()
        for i,v in restored.items():
            if i!=excluded:
                keep=(v<low)|((v==low)&(i<idx))
                low[keep]=v[keep]
                idx[keep]=i
        output[key]=(low/denom,idx)
    return output


def passed(rows):
    return all(min(row['gain'],row['lower_97_5'],*row['omissions'])>0 for row in rows)


def schedule(field):
    return [16384,65536] if any(row['gain']>0 for row in field.values()) else [16384]


def compare(x,n,labels,candidates,omitted,draws):
    w=draws_for(len(n),draws,689)
    denom=w@n
    methods={k:w@values/denom for k,values in candidates.items()}
    direct={k:summary(ANCHOR,k,k,1,methods[ANCHOR],v,draws) for k,v in methods.items() if k!=ANCHOR}
    field={}
    chosen=best(x,n,w,omitted)
    # Check the screen against every original contender on the full panel, all
    # omissions and the first draws, independently of the component-wise bound.
    prefix=1+len(n)+min(draws,16)
    full=w[:prefix]@x/denom[:prefix,None]
    for k,(loss,winner) in chosen.items():
        skip=omitted[k]
        if skip is not None:
            saved=full[:,skip].copy()
            full[:,skip]=np.inf
        np.testing.assert_allclose(loss[:prefix],full.min(1),atol=2.e-13,rtol=0.)
        winner[:prefix]=full.argmin(1)
        if skip is not None:
            full[:,skip]=saved
        row=summary(k,'field',labels[winner[0]],len(labels)-int(skip is not None),methods[k],loss,draws)
        row['omit_winner']=[labels[j] for j in winner[1:1+len(n)]]
        field[k]=row
    return dict(direct=direct,field=field)


def rotation_checks(previous,labels,rotations,omitted):
    def one(mask):
        older=previous[mask].mean(0)
        costs={k:float(v[mask].mean()) for k,v in rotations.items()}
        direct={k:v-costs[ANCHOR] for k,v in costs.items() if k!=ANCHOR}
        field={}
        for k,skip in omitted.items():
            current=older.copy()
            if skip is not None:
                current[skip]=np.inf
            winner=current.argmin()
            field[k]=dict(winner=labels[winner],gain=float(current[winner]-costs[k]))
        return dict(costs=costs,direct=direct,field=field)
    ix=np.arange(len(previous))
    return dict(each=[one(ix==i) for i in ix],drop=[one(ix!=i) for i in ix])


def reconstruct(y,chrom,bank,labels,sums,splits):
    order=np.unique(chrom)
    forecasts=mixtures(bank)
    selected,rotations={},{}
    for k,pred in {**bank,**forecasts}.items():
        error=np.abs(pred-y)
        totals=np.array([error[chrom==c].mean(1).sum() for c in order])
        individual=error.mean(0)
        if k in bank or k in PRESENT:
            idx=labels.index(PRESENT.get(k,k))
            np.testing.assert_allclose(totals,sums[:,idx],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(individual,splits[:,idx],atol=1.e-12,rtol=0.)
            totals,individual=sums[:,idx],splits[:,idx]
        if k in forecasts:
            selected[k]=totals
            rotations[k]=individual
    return selected,rotations


def checked(path,pin):
    from hashlib import file_digest
    with path.open('rb') as f:
        require(file_digest(f,'sha256').hexdigest()==pin,'Changed file '+str(path))
    return path


def sources(study):
    original=study==793
    source=BASE/('2026-12-18-systems-redistribution-'+('profiles' if original else 'forecast'))/'predictions'
    destination=('profiles-test/assessment' if original else 'assessment/scores')
    home=BASE/('2026-12-18-systems-redistribution-'+destination)
    issue=receipt(source/'issued.json',ISSUES[study])
    with gzip.open(checked(home/'comparisons.json.gz',SCORES[study+1])) as f:
        report=json.load(f)
    require(report['study']==study+1 and issue['study']==study and issue['nominee']==CONSENSUS
            and report['issued' if original else 'forecast']==ISSUES[study],'Wrong assessment')
    methods=issue['methods']
    labels,_=build_field(methods)
    require(len(labels)==51245 and labels==report['names' if original else 'labels'],'Changed field')
    return source,home,issue,report,labels


def load(tag,key,settings,q):
    source,home,issue,report,labels=settings
    older=tag!='drug'
    block=report['panels'][tag][key] if older else report['panels'][key]
    folder=tag+'/'+key if older else key
    raw_root=BASE/('2026-12-18-systems-'+(tag+'-frozen-data' if older else 'redistribution-acquisition/issued'))
    raw_meta=receipt(raw_root/'issued.json',ACQUISITIONS[tag])
    name=key.split('_')[0]+'.npz'
    with np.load(checked(raw_root/name,raw_meta['files'][name])) as raw:
        axis,values=raw['common'],raw['raw']
    packet=folder+'/forecasts.npz'
    with np.load(checked(source/packet,issue['files'][packet])) as submitted:
        np.testing.assert_array_equal(axis,submitted['common'])
        np.testing.assert_array_equal(submitted['labels'],issue['methods'])
        chrom=submitted['chromosome']
        y=targets(values,submitted['groups'],q)
        p=submitted['predictions']
        bank={k:p[issue['methods'].index(k)].copy() for k in INPUTS}
        del p
    require(len(y)==block['genes'] and block['q']==q and np.isfinite(y).all(),'Mismatched assay')
    file=(tag+'_' if older else '')+key+'.npz'
    pin=block['losses'][file] if older else block['totals']
    with np.load(checked(home/file,pin)) as previous:
        order,n=np.unique(chrom,return_counts=True)
        np.testing.assert_array_equal(order,previous['chromosomes'])
        np.testing.assert_array_equal(n,previous['counts'])
        sums=previous['sums'] if older else previous['rotation_sums'].mean(0)
        splits=previous['split_points' if older else 'rotation_points']
        np.testing.assert_allclose(sums.sum(0)/len(y),previous['points'],atol=2e-13,rtol=0.)
        np.testing.assert_allclose(splits.mean(0),previous['points'],atol=2e-13,rtol=0.)
        omitted=(sums.sum(0)-sums)/(len(y)-n[:,None])
        np.testing.assert_allclose(omitted,previous['omissions'],atol=2e-13,rtol=0.)
    selected,rotations=reconstruct(y,chrom,bank,labels,sums,splits)
    return order,n,sums,splits,selected,rotations,block if older else block['all']


def normal():
    if sys.platform=='darwin':
        while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            time.sleep(8)


def panel(tag,key,settings,q):
    labels=settings[-1]
    order,n,x,splits,selected,rotations,previous=load(tag,key,settings,q)
    excluded={k:labels.index(PRESENT[k]) if k in PRESENT else None for k in selected}
    runs={}
    for draws in (16384,65536):
        normal()
        run=compare(x,n,labels,selected,excluded,draws)
        runs[str(draws)]=run
        # The unchanged consensus must match its original full-field evaluation.
        if str(draws) in previous['runs']:
            old=previous['runs'][str(draws)][CONSENSUS]['unrestricted']
            replay=run['field'][CONSENSUS]
            for k in ('gain','omissions','lower_97_5','upper_97_5','loss','rival_loss'):
                np.testing.assert_allclose(old[k],replay[k],atol=2.e-12,rtol=0.)
        if draws==16384 and len(schedule(run['field']))==1:
            break
    decisions={group:{k:passed([r[group][k] for r in runs.values()]) for k in keys}
               for group,keys in run.items()}
    split=rotation_checks(splits,labels,rotations,excluded)
    path=ROOT/'assessment'/(tag+'_'+key+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,chromosomes=order,counts=n,labels=list(selected),
                            sums=np.stack(list(selected.values()),axis=1),
                            rotation_errors=np.stack(list(rotations.values()),axis=1))
    return dict(q=q,genes=int(n.sum()),chromosomes=order.tolist(),rotations=split,
                runs=runs,decisions=decisions)


def main():
    checked(REPO/PLAN,PLAN_PIN)
    normal()
    old,new=sources(793),sources(797)
    require(old[-1]==new[-1],'Inconsistent labels')
    out=ROOT/'assessment'
    out.mkdir()
    panels={}
    for scale,q in [('primary',.1),('sensitivity',1.)]:
        for tag,sites in SITES.items():
            for site in sites:
                normal()
                key=site+'_'+scale
                packet=panel(tag,key,new if tag=='drug' else old,q)
                panels[tag+'/'+key]=packet
                with (out/(tag+'_'+key+'.json')).open('x') as f:
                    print(json.dumps(packet,allow_nan=False),file=f)
                run=packet['runs']['16384']
                print(tag,key,{g:{k:round(row['gain_pct'],5) for k,row in rows.items()}
                               for g,rows in run.items()},flush=True)
    doc=dict(study=803,plan=PLAN_PIN,acquisitions=ACQUISITIONS,issues=ISSUES,scores=SCORES,
             anchor=ANCHOR,present=PRESENT,seed=689,panels=panels)
    with (out/'comparisons.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
