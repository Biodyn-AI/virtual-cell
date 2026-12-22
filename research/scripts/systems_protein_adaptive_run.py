"""Study 875. Four-to-two training and assessment against every study 872 forecast."""
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_protein_adaptive as model
from scripts import systems_protein_rebuild_run as previous
from scripts import systems_protein_ceiling_run as ceiling
from scripts import five_expected_rank_run as prior
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write

ROOT=previous.ROOT.parent/'2026-12-19-systems-protein-adaptive'
PARENT='30c89e8d98ce08899464589e3a41127d24adf7f673eb60f3ded8b81e8f1ffa94'
ISSUED=('e0988d4005bdebcc2c6abe883a09da79418bcc96a8bb43d5e92cd84aca94d722',
        '6381d8b1addb19538c0ce9e5a6cbcc800bfd1e04f09036241dcdae0efa63ebd9',
        'a990e4fe298a4c2370ddc09a4bb7e86c40c0648be8ef738ad2d45c10f770c239')
REPORT='56add6ec946bb7691caad0b2c139445f10a9fa54bf5e1d846e058648decc03ce'
ARCHIVE='9bb6a83b3a4f36118102481c25f2431c640041ead6e3cbe58cbed50e96949a8f'


def training(index,receipt,site):
    pair=previous.PAIRS[index]
    check(receipt['pair']==list(pair) and receipt['allowed']==previous.model.eligible(pair)
          and site in receipt['allowed'],'Incorrect training cohort')
    permitted=previous.model.eligible(pair,site)
    check(receipt['inner'][site]['training']==permitted,'Contaminated cross-fit')
    return permitted


def parent(index):
    r=read(checked(previous.ROOT/str(index)/'issued.json',ISSUED[index]))
    check(r['study']==872 and r['lock']==PARENT and r['index']==index,'Wrong parent fold')
    for s in r['allowed']:
        training(index,r,s)
    return r


def sources(lock):
    for line in checked(ROOT/'frozen.sha256',lock).read_text().splitlines():
        pin,file=line.split('  ',1)
        checked(ROOT/file,pin)
    for name,pin in read(ROOT/'program.json').items():
        checked(prior.REPO/name,pin)
    checked(previous.ROOT/'SHA256SUMS',ARCHIVE)
    return previous.sources(PARENT)


def inner(index,receipt,s,people,original,packets,banks,replay):
    """No query response reader. Recreate predictions from the proper three-site fit."""
    training(index,receipt,s)
    file=s+'_fit.npz'
    with np.load(checked(previous.ROOT/str(index)/file,receipt['files'][file])) as f:
        fit=tuple(f['arr_'+str(j)] for j in range(5))
    ref=previous.reference(s,replay)
    for key,pin in people.items():
        ids,direct,x,h,z=previous.direct(s,key,pin,banks,original,packets,replay)
        bank=previous.model.predict(direct,x,fit,ref,h,z)
        yield key,ids,bank


def received(index,receipt,site,people):
    """A receiving packet is only allowed in its own historical outer fold."""
    check(site in previous.PAIRS[index] and site not in receipt['allowed'],'Not an excluded site')
    for key in people:
        name=key+'.npz'
        with np.load(checked(previous.ROOT/str(index)/name,receipt['files'][name])) as f:
            yield key,f['ids'],f['pred'][:215].copy()


def features(iterator,people,labels):
    """All reference contexts must exist before the first residual design is built."""
    entries=[]
    rows=[]
    for key,ids,p in iterator:
        with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),people[key])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            check(not np.intersect1d(f['reference_ids'],ids).size,'Overlapping reference and query')
            x=np.vstack((f['x'],f['query']))
            entries.append(model.prepare(x,f['y'],model.anchor(labels,p)))
        rows.append((key,ids,p))
    check(list(people)==[v[0] for v in rows],'Changed participant order')
    for j,(key,ids,p) in enumerate(rows):
        z,layout=model.design(entries,j,labels,p)
        yield key,ids,p,z,layout


def issue(lock,index):
    sites=sources(lock)
    receipt=parent(index)
    original=previous.original()
    names=previous.model.roster(original)
    check(names+list(previous.model.ADDITIONS)==receipt['methods'],'Misaligned previous labels')
    masks=None
    pair=previous.PAIRS[index]
    folder=ROOT/str(index)
    folder.mkdir()
    packets=(read(checked(prior.ROOT/'direct.json',previous.old.recent.OLD_DIRECT))['sites'],
             read(checked(previous.old.recent.ROOT/'direct.json',previous.MOVES))['sites'])
    replay=read(checked(previous.old.ROOT/'replay.json',previous.HISTORY))
    banks=[prior.release(k,'frozen') for k in prior.RANKS[:9]]
    answer=previous.reader()
    allowed=previous.model.eligible(pair)
    training_stats=[]
    proofs={}
    for s in allowed:
        pressure()
        iterator=inner(index,receipt,s,sites[s],original,packets,banks,replay)
        total=0.
        for key,_,p,z,layout in features(iterator,sites[s],names):
            if masks is None:
                masks=layout
            check(masks==layout,'Shifted feature layout')
            # No training query answer enters features, including the anchor.
            truth=previous.targets(answer,allowed,s,key)
            total+=model.moments(p,z,truth)
        training_stats.append(total/len(sites[s]))
        print('Regenerated',s,training(index,receipt,s),pressure(),flush=True)
    stats=np.stack(training_stats)
    prior_cov=checked(previous.ROOT/str(index)/'blends.npz',receipt['files']['blends.npz'])
    with np.load(prior_cov) as archive:
        prior_grams=archive['gram']
    gap=float(np.max(abs(stats[:,:215,:215]-prior_grams.mean(1))))
    check(gap<2.e-14,'Training forecast replay mismatch')
    denom=np.array([previous.model.denominator(g[None,:215,:215]) for g in stats])
    weights,checks=model.fit(stats,masks,names,denom)
    # Only now verify that removing every correction recovers the 872 objective.
    _,proof=model.profile(stats[:,:215,:215]/denom[:,None,None],215,True)
    check(abs(proof['upper']-receipt['proof'][1]['upper'])<2.e-7,'Earlier objective changed')
    proofs.update(baseline=proof,earlier=receipt['proof'][1]['upper'],models=checks,replay_gap=gap)
    files={}
    with (folder/'fit.npz').open('xb') as f:
        np.savez(f,weights=weights,products=stats,denominators=denom)
    files['fit.npz']=digest(folder/'fit.npz')
    cells=0
    for s in pair:
        pressure()
        for key,ids,p,z,layout in features(received(index,receipt,s,sites[s]),sites[s],names):
            check(masks==layout,'Wrong held panel')
            pred=model.predict(p,z,weights)
            check(pred.shape==(len(model.METHODS),len(ids),6) and 0<=pred.min()<=pred.max()<=1
                  and np.max(abs(pred.mean(1)-.5))<2.e-12,'Invalid issued ranks')
            file=key+'.npz'
            with (folder/file).open('xb') as f:
                np.savez(f,pred=pred,ids=ids)
            files[file]=digest(folder/file)
            cells+=len(ids)
        print('Issued',s,gap,pressure(),flush=True)
    return write(folder/'issued.json',dict(study=875,lock=lock,index=index,pair=pair,allowed=allowed,
                 inner=receipt['inner'],parent=ISSUED[index],methods=list(model.METHODS),files=files,
                 proofs=proofs,groups=masks,cells=cells))


def fields(methods):
    labels,spec=previous.old.rank.field(methods)
    i,j=spec[:,:2].astype(int).T
    public=np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k=np.arange(len(labels))
    check(len(labels)==77180 and methods[218]==model.METHODS[0],'Wrong field')
    return labels,spec,dict(previous=k[j<218],full=k[k!=218],eligible=k[(i!=218)&(j!=218)],
                            single=k[:218],public=k[public[i]&public[j]])


def decision(results):
    def passes(r):
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0.
    def verdict(groups):
        positive=[site for site,record in results.items() if all(passes(record[k]) for k in groups)]
        adverse=[site for site,record in results.items() if any(bounds['97.5'][1]<0 for k in groups
                 for bounds in record[k]['absolute'].values())]
        pairs=[p for p in previous.PAIRS if set(p)<=set(positive)]
        return dict(sites=positive,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    result=verdict(('full','previous'))
    result['attribution']=verdict(('full','previous','adaptive_no_person','adaptive_shuffled','adaptive_context'))
    return result


def preflight(lock,pins,sites):
    check(len(pins)==3,'Incomplete pair receipts')
    methods=previous.preflight(PARENT,ISSUED,sites)
    cells=0
    for index,pair in enumerate(previous.PAIRS):
        folder=ROOT/str(index)
        r=read(checked(folder/'issued.json',pins[index]))
        p=parent(index)
        check(r['study']==875 and r['lock']==lock and r['pair']==list(pair) and r['index']==index
              and r['parent']==ISSUED[index] and r['allowed']==p['allowed'] and r['inner']==p['inner']
              and r['methods']==list(model.METHODS),'Invalid prediction receipt')
        required={'fit.npz'} | {k+'.npz' for s in pair for k in sites[s]}
        check(set(r['files'])==required,'Missing prediction array')
        for path,pin in r['files'].items():
            checked(folder/path,pin)
        cells+=r['cells']
    check(cells==107323,'Historical row count changed')
    return methods+list(model.METHODS)


def scores(i,site,panel,names,keys,sampled,historical):
    people=len(panel)
    plan={d:ceiling.counts(people,i,d) for d in ceiling.DRAWS}
    rows={}
    point=panel.mean(0)
    for k,ids in keys.items():
        best,omitted,_,draws=ceiling.rivals(np.ascontiguousarray(panel[:,ids]),i,sampled,ceiling.DRAWS)
        winner=names[ids[point[ids].argmin()]]
        rank=1+int(np.sum(point[ids]<point[218]))
        rows[k]=previous.contrast(panel[:,218],winner,rank,len(ids),best,omitted,draws,plan)
    for label in ('regret_joint','rebuild_marker','rebuild_shared',*model.METHODS[1:]):
        rows[label]=previous.fixed(panel[:,218],panel[:,names.index(label)],label,plan)
    source=ceiling.ROOT/'analysis'/(site+'.npz')
    with np.load(checked(source,historical['file'])) as f:
        draws={n:f[str(n)] for n in ceiling.DRAWS}
        rows['historical']=previous.contrast(panel[:,218],historical['winner'],None,236215,
                                           historical['best'],f['omitted'],draws,plan)
    return rows


def score(lock,pins):
    sites=sources(lock)
    methods=preflight(lock,pins,sites)
    names,spec,keys=fields(methods)
    with gzip.open(checked(previous.ROOT/'scores/comparisons.json.gz',REPORT)) as f:
        earlier=json.load(f)
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',previous.EARLIER)) as f:
        historical=json.load(f)['sites']
    check(methods[:218]==earlier['methods'] and earlier['pairs']==list(ISSUED),'Changed parent')
    sampled=prior.load_module(ROOT/'fast.py',prior.FAST).sampled
    answer=previous.reader()
    folder=ROOT/'scores'
    folder.mkdir()
    output={}
    sums={}
    for i,(site,people) in enumerate(sites.items()):
        pressure()
        panel=np.empty((len(people),len(names)))
        for j,(k,pin) in enumerate(people.items()):
            path=str(i//2)+'/'+k+'.npz'
            with np.load(previous.ROOT/path) as a,np.load(ROOT/path) as b, \
                 np.load(checked(prior.BANK/'inputs'/(k+'.npz'),pin)) as raw:
                np.testing.assert_array_equal(a['ids'],b['ids'])
                np.testing.assert_array_equal(b['ids'],raw['ids'])
                p=np.concatenate([a['pred'],b['pred']])
            truth=previous.targets(answer,prior.SITES,site,k)
            panel[j]=previous.old.rank.losses(p,truth,spec).mean(0)
        old_file=previous.ROOT/'scores'/(site+'.npy')
        original=np.load(checked(old_file,earlier['participant'][site]))
        np.testing.assert_allclose(panel[:,keys['previous']],original,rtol=0.,atol=2.e-14)
        path=folder/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        sums[site]=digest(path)
        row=scores(i,site,panel,names,keys,sampled,historical[site])
        output[site]=row
        print('Scored',site,{k:round(r['percent'],6) for k,r in row.items()},pressure(),flush=True)
    report=dict(study=875,lock=lock,parents=ISSUED,pairs=pins,methods=methods,sites=output,participant=sums,
                decision=decision(output),previous=REPORT,earlier=previous.EARLIER,rss=pressure())
    with (folder/'summary.csv').open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['site','comparison','rival','rank','count','mse','rival_mse','gain_pct',
                         'worst_omission_pct','draws','low_pct','high_pct'])
        for site,rows in output.items():
            for k,r in rows.items():
                for size in ceiling.DRAWS:
                    writer.writerow([site,k,r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*r['intervals'][size]['97.5']])
    path=folder/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
    return digest(path)


if __name__=='__main__':
    phase,pin,*args=sys.argv[1:]
    check(phase in ('issue','score'),'Invalid phase')
    out=issue(pin,int(args[0])) if phase=='issue' else score(pin,args)
    print('Saved',phase,out,flush=True)
