"""Study 883. Separated visible background and activation, two-site outer exclusion."""
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_protein_states as model
from scripts import systems_protein_adaptive_run as adaptive
from scripts import systems_protein_rebuild_run as previous
from scripts import systems_protein_ceiling_run as ceiling
from scripts import five_expected_rank_run as prior
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write

ROOT=previous.ROOT.parent/'2026-12-19-systems-protein-states'
PARENT='c1a593e3f04523e7f63cfdb850210321acb187ee906625fcfa392cc0f76cbb4a'
ISSUED=('d1944b38a96b10c6b3460068739019820adb6a10c4a46427c00399e3cf756fa4',
        'e69e5b4a55a7def596b28d62da69c9e4973f73fcc5867482a2317253cfec1bdf',
        '6ad6cdc123984521b71293155f282b3e1275d9fa4d4a85f1b712ee9bf8c998a3')
REPORT='fc455ac58f949c28787a627866f177b2bcfd29a1bfdcf212342fe5486ee5cdf0'
ARCHIVE='59af2ead9f234a7c6fcf50b4e4be02465fd225e1e1a9d78bfa1b9b36ef2fa137'


def sources(lock):
    for line in checked(ROOT/'frozen.sha256',lock).read_text().splitlines():
        pin,file=line.split('  ',1)
        checked(ROOT/file,pin)
    for name,pin in read(ROOT/'program.json').items():
        checked(prior.REPO/name,pin)
    checked(adaptive.ROOT/'SHA256SUMS',ARCHIVE)
    return adaptive.sources(PARENT)


def prepare(lock):
    sites=sources(lock)
    folder=ROOT/'views'
    folder.mkdir()
    files={}
    for site,people in sites.items():
        pressure()
        ids=[]
        visible=[]
        refs=[]
        for key,pin in people.items():
            name=key+'.npz'
            with np.load(checked(prior.BANK/'inputs'/name,pin)) as f:
                ids.append(f['ids'])
                check(not np.intersect1d(f['reference_ids'],ids[-1]).size,'Reference overlap')
                visible.append(np.vstack([f['x'],f['query']]))
                refs.append(f['y'])
        parts,notes=model.views(visible,refs)
        for key,axis,v in zip(people,ids,parts,strict=True):
            name=key+'.npz'
            check(v.shape==(len(axis),4,33) and np.isfinite(v).all(),'Wrong visible representation')
            with (folder/name).open('xb') as f:
                np.savez(f,ids=axis,representation=v)
            files[name]=digest(folder/name)
        files[site+'.json']=write(folder/(site+'.json'),notes)
        print('Represented',site,pressure(),flush=True)
    return write(folder/'issued.json',dict(study=883,lock=lock,files=files))


def views(lock,pin,sites):
    record=read(checked(ROOT/'views/issued.json',pin))
    needed={s+'.json' for s in sites}|{k+'.npz' for people in sites.values() for k in people}
    check(record['study']==883 and record['lock']==lock and set(record['files'])==needed,
          'Invalid visible representation receipt')
    return record['files']


def direct(site,people,files,names):
    # The 872 roster has both direct and query-calibrated entries. Never
    # pass a query-calibrated column to a feature map or to the fit.
    index=prior.SITES.index(site)//2
    signed=adaptive.parent(index)
    folder=previous.ROOT/str(index)
    check([signed['methods'][j] for j in model.DIRECT]==names,'Shifted 872 methods')
    with np.load(checked(folder/'outer.npz',signed['files']['outer.npz'])) as f:
        prior_weights=f['arr_4']
    for key in people:
        name=key+'.npz'
        with np.load(checked(folder/name,signed['files'][name])) as bank, \
             np.load(checked(ROOT/'views'/name,files[name])) as panel:
            ids=bank['ids']
            np.testing.assert_array_equal(ids,panel['ids'])
            p=model.select(bank['pred'],prior_weights)
            z=model.design(panel['representation'],p,names)
        yield key,ids,p,z


def replay(products,earlier):
    ids=model.DIRECT
    expected=earlier[:,ids,:][:,:,ids]
    gap=float(np.max(abs(products[:,:len(ids),:len(ids)]-expected)))
    check(gap<2.e-14,'Direct inputs differ from honest inner training inputs')
    return gap


def issue(lock,pin,index):
    sites=sources(lock)
    files=views(lock,pin,sites)
    receipt=adaptive.parent(index)
    names=[receipt['methods'][j] for j in model.DIRECT]
    check(names[176]=='regret_local','Unexpected 855 adjustment')
    pair=previous.PAIRS[index]
    folder=ROOT/str(index)
    folder.mkdir()
    answer=previous.reader()
    allowed=previous.model.eligible(pair)
    training_stats=[]
    for site in allowed:
        pressure()
        total=0.
        training=adaptive.training(index,receipt,site)
        file=site+'_fit.npz'
        with np.load(checked(previous.ROOT/str(index)/file,receipt['files'][file])) as f:
            check(not f['arr_4'][5].any(),'Contaminated three-laboratory local prior')
        for key,_,p,z in direct(site,sites[site],files,names):
            truth=previous.targets(answer,allowed,site,key)
            total+=model.adaptive.moments(p,z,truth)
        training_stats.append(total/len(sites[site]))
        print('Recovered',site,training,pressure(),flush=True)
    stats=np.stack(training_stats)
    prior_cov=checked(previous.ROOT/str(index)/'blends.npz',receipt['files']['blends.npz'])
    with np.load(prior_cov) as archive:
        gap=replay(stats,archive['gram'].mean(1))
    denom=np.array([previous.model.denominator(g[None,:177,:177]) for g in stats])
    weights,checks=model.fit(stats,denom,names)
    out={}
    with (folder/'fit.npz').open('xb') as f:
        np.savez(f,weights=weights,products=stats,denominators=denom)
    out['fit.npz']=digest(folder/'fit.npz')
    cells=0
    for site in pair:
        pressure()
        for key,ids,p,z in direct(site,sites[site],files,names):
            pred=model.adaptive.predict(p,z,weights)
            check(pred.shape==(len(model.METHODS),len(ids),6) and 0<=pred.min()<=pred.max()<=1
                  and np.max(abs(pred.mean(1)-.5))<2.e-12,'Invalid issued ranks')
            file=key+'.npz'
            with (folder/file).open('xb') as f:
                np.savez(f,pred=pred,ids=ids)
            out[file]=digest(folder/file)
            cells+=len(ids)
        print('Issued',site,gap,pressure(),flush=True)
    return write(folder/'issued.json',dict(study=883,lock=lock,index=index,pair=pair,allowed=allowed,
                 inner=receipt['inner'],parent=ISSUED[index],methods=list(model.METHODS),files=out,
                 proofs=dict(models=checks,replay_gap=gap),groups=model.groups(),cells=cells,
                 views=pin,direct=names,ingredients=list(adaptive.ISSUED)))


def fields(methods):
    labels,spec=previous.old.rank.field(methods)
    i,j=spec[:,:2].astype(int).T
    public=np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k=np.arange(len(labels))
    check(len(labels)==83426 and methods[227]==model.METHODS[0],'Wrong field')
    return labels,spec,dict(previous=k[j<227],full=k[k!=227],eligible=k[(i!=227)&(j!=227)],
                            single=k[:227],public=k[public[i]&public[j]])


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
    result['attribution']=verdict(('full','previous','states_linked','states_constant','states_raw'))
    return result


def preflight(lock,pins,sites,view_pin):
    check(len(pins)==3,'Incomplete pair receipts')
    methods=adaptive.preflight(PARENT,ISSUED,sites)
    for key,pin in views(lock,view_pin,sites).items():
        checked(ROOT/'views'/key,pin)
    cells=0
    for index,pair in enumerate(previous.PAIRS):
        folder=ROOT/str(index)
        r=read(checked(folder/'issued.json',pins[index]))
        p=adaptive.parent(index)
        check(r['study']==883 and r['views']==view_pin and r['ingredients']==list(adaptive.ISSUED) and r['lock']==lock and r['pair']==list(pair) and r['index']==index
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
        rank=1+int(np.sum(point[ids]<point[227]))
        rows[k]=previous.contrast(panel[:,227],winner,rank,len(ids),best,omitted,draws,plan)
    for label in ('regret_joint','rebuild_marker','rebuild_shared','adaptive_joint',*model.METHODS[1:]):
        rows[label]=previous.fixed(panel[:,227],panel[:,names.index(label)],label,plan)
    source=ceiling.ROOT/'analysis'/(site+'.npz')
    with np.load(checked(source,historical['file'])) as f:
        draws={n:f[str(n)] for n in ceiling.DRAWS}
        rows['historical']=previous.contrast(panel[:,227],historical['winner'],None,236215,
                                           historical['best'],f['omitted'],draws,plan)
    return rows


def score(lock,view_pin,pins):
    sites=sources(lock)
    methods=preflight(lock,pins,sites,view_pin)
    names,spec,keys=fields(methods)
    with gzip.open(checked(adaptive.ROOT/'scores/comparisons.json.gz',REPORT)) as f:
        earlier=json.load(f)
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',previous.EARLIER)) as f:
        historical=json.load(f)['sites']
    check(methods[:227]==earlier['methods'] and earlier['pairs']==list(ISSUED),'Changed parent')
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
            with np.load(previous.ROOT/path) as a,np.load(adaptive.ROOT/path) as b, \
                 np.load(ROOT/path) as c, \
                 np.load(checked(prior.BANK/'inputs'/(k+'.npz'),pin)) as raw:
                np.testing.assert_array_equal(a['ids'],b['ids'])
                np.testing.assert_array_equal(b['ids'],raw['ids'])
                np.testing.assert_array_equal(c['ids'],raw['ids'])
                p=np.concatenate([a['pred'],b['pred'],c['pred']])
            truth=previous.targets(answer,prior.SITES,site,k)
            panel[j]=previous.old.rank.losses(p,truth,spec).mean(0)
        old_file=adaptive.ROOT/'scores'/(site+'.npy')
        original=np.load(checked(old_file,earlier['participant'][site]))
        np.testing.assert_allclose(panel[:,keys['previous']],original,rtol=0.,atol=2.e-14)
        path=folder/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        sums[site]=digest(path)
        row=scores(i,site,panel,names,keys,sampled,historical[site])
        output[site]=row
        print('Scored',site,{k:round(r['percent'],6) for k,r in row.items()},pressure(),flush=True)
    report=dict(study=883,lock=lock,views=view_pin,ingredients=adaptive.ISSUED,parents=ISSUED,pairs=pins,methods=methods,sites=output,participant=sums,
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
    check(phase in ('prepare','issue','score'),'Invalid phase')
    if phase=='prepare':
        out=prepare(pin)
    elif phase=='issue':
        out=issue(pin,args[0],int(args[1]))
    else:
        out=score(pin,args[0],args[1:])
    print('Saved',phase,out,flush=True)
