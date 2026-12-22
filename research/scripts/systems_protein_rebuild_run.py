"""Study 872. Run one fresh process per outer pair before any common scoring."""
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_protein_ceiling_run as ceiling
from scripts import systems_protein_regret_run as old
from scripts import systems_protein_rebuild as model
from scripts import five_expected_rank_run as prior
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write
from scripts.repeat_percentile_score import percentile

ROOT = old.ROOT.parent/'2026-12-19-systems-protein-rebuild'
MOVES = '780190abd5a6653c96774dffeb0a085818a1f0befb3088ea9e6bb8f06a967d56'
HISTORY = '3330ae5e6fa2affd1ee27e8d93201f219948fe75b2dd5a4d83e835a337306fea'
ISSUE = '8e1bd004bca55d0d4c88fc632f2716e4c5c13395562c6aa41567b2280fe344ba'
EARLIER = '812502d13983c9eb3b81ff0c4eed99d29cc8b45bd103851a23636ce88749df91'
PAIRS = model.regret.PAIRS


def original():
    return prior.roster()+list(old.recent.model.METHODS)+list(old.model.METHODS)


def sources(lock):
    for line in checked(ROOT/'frozen.sha256',lock).read_text().splitlines():
        pin,file = line.split('  ',1)
        checked(ROOT/file,pin)
    for file,pin in read(ROOT/'program.json').items():
        checked(prior.REPO/file,pin)
    return old.authenticated('4e4dc37f9a5b7067e96abd9fb707b172cb60ee8cc6a291919b323a1c8999415b')


def targets(reader,allowed,site,key):
    if site not in allowed:
        raise ValueError('Attempted to access a withheld cohort')
    return percentile(reader(site,key))


def reader():
    return prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets


def reference(site,replay):
    path = old.ROOT/'features'/(site+'_grams.npz')
    with np.load(checked(path,replay['checks'][site]['grams'])) as d:
        return tuple(d[k] for k in ('gram','rotated','directions'))


def designs(site,key,packets):
    first,moved = packets
    name = key+'.npz'
    with np.load(checked(prior.ROOT/'direct'/name,first[site][key])) as a, \
         np.load(checked(old.recent.ROOT/'direct'/name,moved[site][key])) as b:
        x = old.recent.design(a['previous'],a['extra'],b['terms'])
        return x,a['values'],b['values'],b['ids']


def training(site,people,refs,packets,answer,allowed):
    """The three earlier matrices are rechecked with training rows at prediction time."""
    blocks=[]
    for family in ('conditional','schedule','diversity'):
        path=prior.release(family,'frozen')('moments.npz')
        with np.load(path) as f:
            blocks.append(f[site])
    transport=np.zeros((6,281,281))
    for k in people:
        x=designs(site,k,packets)[0]
        transport += old.rank.moments(x,targets(answer,allowed,site,k))
    return (*blocks,transport/len(people),refs)


def direct(site,key,pin,banks,all_names,packets,replay):
    """Whitelist the direct columns in each signed archive before feature construction."""
    x,a,b,ids=designs(site,key,packets)
    name=key+'.npz'
    rows=[]
    offset=0
    for bank in banks:
        with np.load(bank('forecasts/'+name)) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            labels=f['names'].tolist()
            end=offset+len(labels)
            check(labels==all_names[offset:end],'Wrong source forecasts')
            keep=model.DIRECT[(model.DIRECT>=offset)&(model.DIRECT<end)]-offset
            rows.append(f['pred'][keep])
        offset=end
    check(offset==338,'Expected all direct sources through study 501')
    static=np.concatenate([*rows,a,b[None]])
    with np.load(checked(prior.BANK/'inputs'/name,pin)) as raw, \
         np.load(checked(old.ROOT/'features'/name,replay['sites'][site][key])) as f:
        np.testing.assert_array_equal(raw['ids'],ids)
        np.testing.assert_array_equal(f['ids'],ids)
        history=f['p']
        z=old.model.features(raw['query'],history,f['state'],f['variance'])
    return ids,static,model.features(x,static),history,z


def coefficients(allowed,records,dest):
    """Poison every excluded site. Compare with physically absent records."""
    filtered={s:records[s] for s in allowed}
    forecast=model.fit(allowed,filtered)
    sentinel={k:filtered.get(k,object()) for k in prior.SITES}
    replay=model.fit(allowed,sentinel)
    for a,b in zip(forecast,replay,strict=True):
        np.testing.assert_array_equal(a,b)
    with dest.open('xb') as f:
        np.savez(f,*forecast)
    return forecast,digest(dest)


def issue(lock,index):
    sites=sources(lock)
    pair=PAIRS[index]
    allowed=model.eligible(pair)
    labels=original()
    names=model.roster(labels)+list(model.ADDITIONS)
    replay=read(checked(old.ROOT/'replay.json',HISTORY))
    issued=read(checked(old.ROOT/'forecasts.json',ISSUE))
    packets=read(checked(prior.ROOT/'direct.json',old.recent.OLD_DIRECT))['sites'],read(
        checked(old.recent.ROOT/'direct.json',MOVES))['sites']
    banks=[prior.release(k,'frozen') for k in prior.RANKS[:9]]
    dest=ROOT/str(index)
    dest.mkdir()
    answer=reader()
    records={}
    for s in allowed:
        pressure()
        records[s]=training(s,sites[s],reference(s,replay),packets,answer,allowed)
        print('Training moments',s,flush=True)
    links={}
    stats={}
    gram=[]
    for s in allowed:
        train=model.eligible(pair,s)
        weights,sha=coefficients(train,records,dest/(s+'_fit.npz'))
        links[s+'_fit.npz']=sha
        accumulated=[np.zeros_like(g) for g in records[s][:3]]
        held=np.zeros((6,215,215))
        for key,pin in sites[s].items():
            _,p,x,h,z=direct(s,key,pin,banks,labels,packets,replay)
            predictions=model.predict(p,x,weights,records[s][4],h,z)
            truth=targets(answer,allowed,s,key)
            for i,arr in enumerate(accumulated):
                value=old.rank.moments(x[i],truth)
                arr += value.mean(0) if not i else value
            held += model.gram(predictions,truth)
        gaps=[float(abs(g/len(sites[s])-m).max())
              for g,m in zip(accumulated,records[s][:3],strict=True)]
        check(max(gaps)<2.e-12,'Reconstructed moments differ '+str(gaps))
        stats[s]=dict(training=train,gaps=gaps)
        gram.append(held/len(sites[s]))
        print('Inner replay',s,train,gaps,pressure(),flush=True)
    g=np.stack(gram)
    blend,proof=model.blend(g)
    with (dest/'blends.npz').open('xb') as f:
        np.savez(f,gram=g,weights=blend)
    links['blends.npz']=digest(dest/'blends.npz')
    weights,links['outer.npz']=coefficients(allowed,records,dest/'outer.npz')
    gap=0.
    cells=0
    for s in pair:
        personal=reference(s,replay)
        for key,pin in sites[s].items():
            ids,p,x,h,z=direct(s,key,pin,banks,labels,packets,replay)
            base=model.predict(p,x,weights,personal,h,z)
            name=key+'.npz'
            prior_path=old.ROOT/'forecasts'/name
            with np.load(checked(prior_path,issued['sites'][s][key])) as f:
                np.testing.assert_array_equal(ids,f['ids'])
                gap=max(gap,float(abs(base[158:184]-f['pred']).max()))
                check(gap<2e-12,'Outer 855 prediction mismatch')
            combined=np.einsum('amk,knm->anm',blend,base)
            pred=np.concatenate((base,combined))
            check(len(pred)==218 and np.isfinite(pred).all(),'Invalid output')
            with (dest/name).open('xb') as out:
                np.savez(out,pred=pred,ids=ids)
            links[name]=digest(dest/name)
            cells+=len(ids)
        print('Issued outer',s,gap,pressure(),flush=True)
    return write(dest/'issued.json',dict(study=872,lock=lock,index=index,pair=pair,allowed=allowed,
                 inner=stats,proof=proof,methods=names,files=links,earlier_gap=gap,cells=cells))


def fields(labels):
    names,spec=old.rank.field(labels)
    i,j=spec[:,:2].astype(int).T
    public=np.isin(labels,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k=np.arange(len(names))
    return names,spec,dict(previous=k[j<215],full=k[k!=215],single=k[:215],
                           public=k[public[i]&public[j]],
                           regret_full=k[(j<215)&(k!=labels.index('regret_joint'))])


def contrast(cost,winner,rank,total,best,omitted,draws,plan):
    r,_=ceiling.sensitivity(cost,best,omitted,draws,plan)
    r.update(winner=winner,rank=rank,rivals=total,
             absolute={n:ceiling.intervals(ref-plan[n]@cost/len(cost)) for n,ref in draws.items()})
    return r


def fixed(cost,rival,label,plan):
    n=len(cost)
    return contrast(cost,label,int(1+(float(rival.mean())<cost.mean())),1,float(rival.mean()),
                    (rival.sum()-rival)/(n-1),{s:p@rival/n for s,p in plan.items()},plan)


def decision(scores):
    def passes(row):
        return min(row['gain'],min(row['omissions']),
                   *[r['97.5'][0] for r in row['absolute'].values()])>0.
    def qualify(keys):
        sites=[s for s,g in scores.items() if all(passes(g[k]) for k in keys)]
        pairs=[p for p in PAIRS if set(p)<=set(sites)]
        adverse=[s for s,g in scores.items() if any(a['97.5'][1]<0 for k in keys
                                                  for a in g[k]['absolute'].values())]
        return dict(pairs=pairs,adverse=adverse,sites=sites,qualifies=bool(pairs) and not adverse)
    summary=qualify(['full','previous'])
    summary['attribution']=qualify(['full','previous','without855'])
    return summary


def preflight(lock,pins,sites):
    check(len(pins)==3,'Missing pair receipt')
    labels=model.roster(original())+list(model.ADDITIONS)
    cells=0
    for i,pair in enumerate(PAIRS):
        folder=ROOT/str(i)
        receipt=read(checked(folder/'issued.json',pins[i]))
        check(receipt['study']==872 and receipt['lock']==lock and receipt['index']==i
              and receipt['pair']==list(pair) and receipt['methods']==labels
              and receipt['allowed']==model.eligible(pair),'Wrong issuance')
        required={'outer.npz','blends.npz'} | {k+'.npz' for s in pair for k in sites[s]}
        for s in receipt['allowed']:
            check(receipt['inner'][s]['training']==model.eligible(pair,s),'Invalid inner split')
            required.add(s+'_fit.npz')
        check(set(receipt['files'])==required,'Missing forecast')
        for path,pin in receipt['files'].items():
            checked(folder/path,pin)
        cells+=receipt['cells']
    check(cells==107323,'Historical row count changed')
    return labels


def participant(folder,site,key,pin,read_answers,spec):
    with np.load(folder/(key+'.npz')) as f,np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as raw:
        np.testing.assert_array_equal(f['ids'],raw['ids'])
        p=f['pred']
    y=targets(read_answers,prior.SITES,site,key)
    check(p.shape==(218,len(y),6),'Misaligned query rows')
    costs=old.rank.losses(p,y,spec).mean(0)
    np.testing.assert_allclose(costs[:218],((p-y)**2).mean((1,2)),rtol=0.,atol=2e-14)
    return costs


def report_site(i,site,bank,names,keys,sampled,legacy):
    people=len(bank)
    plan={d:ceiling.counts(people,i,d) for d in ceiling.DRAWS}
    rows={}
    point=bank.mean(0)
    for k,ids in keys.items():
        j=183 if k=='regret_full' else 215
        best,omitted,_,draws=ceiling.rivals(np.ascontiguousarray(bank[:,ids]),i,sampled,ceiling.DRAWS)
        winner=names[ids[point[ids].argmin()]]
        rank=1+int(np.sum(point[ids]<point[j]))
        rows[k]=contrast(bank[:,j],winner,rank,len(ids),best,omitted,draws,plan)
    for key,j in [('shared',216),('without855',217),('regret_joint',183)]:
        rows[key]=fixed(bank[:,215],bank[:,j],names[j],plan)
    # This separate field used the other held site's answers in several older calibrations.
    file=ceiling.ROOT/'analysis'/(site+'.npz')
    with np.load(checked(file,legacy['file'])) as f:
        draws={n:f[str(n)] for n in ceiling.DRAWS}
        rows['historical']=contrast(bank[:,215],legacy['winner'],None,236215,legacy['best'],
                                    f['omitted'],draws,plan)
    return rows


def score(lock,pins):
    sites=sources(lock)
    labels=preflight(lock,pins,sites)
    names,spec,keys=fields(labels)
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',EARLIER)) as f:
        historical=json.load(f)['sites']
    sampled=prior.load_module(ceiling.ROOT/'fast.py',prior.FAST).sampled
    read_answers=reader()
    output=ROOT/'scores'
    output.mkdir()
    allrows={}
    sums={}
    for i,(site,people) in enumerate(sites.items()):
        pressure()
        folder=ROOT/str(i//2)
        bank=np.stack([participant(folder,site,k,pin,read_answers,spec) for k,pin in people.items()])
        path=output/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,bank)
        sums[site]=digest(path)
        row=report_site(i,site,bank,names,keys,sampled,historical[site])
        allrows[site]=row
        print('Scored',site,{k:round(r['percent'],6) for k,r in row.items()},pressure(),flush=True)
    report=dict(study=872,lock=lock,pairs=pins,methods=labels,sites=allrows,participant=sums,
                decision=decision(allrows),earlier=EARLIER,rss=pressure())
    with (output/'summary.csv').open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['site','comparison','rival','rank','count','mse','rival_mse','gain_pct',
                         'worst_omission_pct','draws','low_pct','high_pct'])
        for site,rows in allrows.items():
            for k,r in rows.items():
                for size in ceiling.DRAWS:
                    writer.writerow([site,k,r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*r['intervals'][size]['97.5']])
    path=output/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
    return digest(path)


if __name__=='__main__':
    phase,pin,*args=sys.argv[1:]
    check(phase in ('issue','score'),'Invalid phase')
    out=issue(pin,int(args[0])) if phase=='issue' else score(pin,args)
    print('Saved',phase,out,flush=True)
