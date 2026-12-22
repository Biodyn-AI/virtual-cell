"""960. Evaluate complete paired rank receipts only after all three joins."""
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_protein_repeatability as model
from scripts import systems_protein_repeatability_recovery as source
from scripts import systems_protein_rebuild_run as base
from scripts import systems_protein_ceiling_run as ceiling
from scripts import five_expected_rank_run as prior
from scripts.five_expected_rank_run import checked,check,read,digest,pressure

ROOT=model.ROOT
INDEX=236
FIXED=['regret_joint','rebuild_marker','rebuild_shared','adaptive_joint',
       *source.states.model.METHODS,*model.NAMES[1:]]


def fields(methods):
    check(methods[INDEX:]==model.NAMES,'Wrong additions')
    labels,spec=base.old.rank.field(methods)
    i,j=spec[:,:2].astype(int).T
    public=np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k=np.arange(len(labels))
    check(len(labels)==94376 and (j<INDEX).sum()==83426,'Wrong field')
    return labels,spec,dict(previous=k[j<INDEX],full=k[k!=INDEX],eligible=k[(i!=INDEX)&(j!=INDEX)],
                            single=k[:INDEX],individuals=k[(i==j)&(i!=INDEX)],public=k[public[i]&public[j]])


def decision(results):
    def passes(r):
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0.
    def verdict(groups):
        positive=[site for site,record in results.items() if all(passes(record[k]) for k in groups)]
        adverse=[site for site,record in results.items() if any(bounds['97.5'][1]<0 for k in groups
                 for bounds in record[k]['absolute'].values())]
        pairs=[p for p in base.PAIRS if set(p)<=set(positive)]
        return dict(sites=positive,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    result=verdict(('full','previous'))
    result['attribution']=verdict(('full','previous','repeat960/single','repeat960/shuffled','repeat960/displaced'))
    return result


def preflight(lock,twins,pins,sites):
    methods=source.states.preflight(source.LOCK,source.PINS,sites,source.VIEW)
    cells=0
    for i,(pair,pin) in enumerate(zip(base.PAIRS,pins,strict=True)):
        folder=ROOT/str(i)
        r=read(checked(folder/'issued.json',pin))
        _,p=model.recovered(i,r['replay'],sites)
        check(r['study']==960 and r['lock']==lock and r['pair']==list(pair) and r['index']==i
              and r['twins']==twins and r['allowed']==p['allowed'] and r['inner']==p['inner']
              and r['methods']==model.NAMES,'Invalid prediction receipt')
        required={'fit.npz'}|{k+'.npz' for s in pair for k in sites[s]}
        check(set(r['files'])==required,'Missing prediction array')
        for path,sha in r['files'].items():
            checked(folder/path,sha)
        cells+=r['cells']
    check(cells==107323,'Historical row count changed')
    return methods+model.NAMES


def scores(i,site,panel,names,keys,sampled,historical):
    people=len(panel)
    plan={d:ceiling.counts(people,i,d) for d in ceiling.DRAWS}
    rows={}
    point=panel.mean(0)
    # The eligible, previous and full contests share almost all competitors.
    # Reselect the best within disjoint sets then take paired minima.
    def select(ids):
        b,o,_,r=ceiling.rivals(np.ascontiguousarray(panel[:,ids]),i,sampled,ceiling.DRAWS)
        return b,o,r
    def add(before,ids):
        b,o,r=select(ids)
        return min(before[0],b),np.minimum(before[1],o),{k:np.minimum(before[2][k],v) for k,v in r.items()}
    cache={'previous':select(keys['previous'])}
    cache['eligible']=add(cache['previous'],np.setdiff1d(keys['eligible'],keys['previous']))
    cache['full']=add(cache['eligible'],np.setdiff1d(keys['full'],keys['eligible']))
    for k,ids in keys.items():
        winner=names[ids[point[ids].argmin()]]
        rank=1+int(np.sum(point[ids]<point[INDEX]))
        values=cache[k] if k in cache else select(ids)
        rows[k]=base.contrast(panel[:,INDEX],winner,rank,len(ids),*values,plan)
    for label in FIXED:
        rows[label]=base.fixed(panel[:,INDEX],panel[:,names.index(label)],label,plan)
    path=ceiling.ROOT/'analysis'/(site+'.npz')
    with np.load(checked(path,historical['file'])) as f:
        draws={n:f[str(n)] for n in ceiling.DRAWS}
        rows['historical']=base.contrast(panel[:,INDEX],historical['winner'],None,236215,
                                           historical['best'],f['omitted'],draws,plan)
    return rows


def score(lock,twins,pins):
    sites,_=model.authenticate(lock,twins)
    methods=preflight(lock,twins,pins,sites)
    names,spec,keys=fields(methods)
    with gzip.open(checked(source.states.ROOT/'scores/comparisons.json.gz',source.REPORT)) as f:
        earlier=json.load(f)
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',base.EARLIER)) as f:
        historical=json.load(f)['sites']
    check(methods[:INDEX]==earlier['methods'] and earlier['pairs']==list(source.PINS),'Changed parent')
    sampled=prior.load_module(ROOT/'fast.py',prior.FAST).sampled
    answer=base.reader()
    folder=ROOT/'scores'
    folder.mkdir()
    output={}
    sums={}
    for i,(site,people) in enumerate(sites.items()):
        pressure()
        panel=np.empty((len(people),len(names)))
        for j,(k,pin) in enumerate(people.items()):
            path=str(i//2)+'/'+k+'.npz'
            with np.load(checked(prior.BANK/'inputs'/(k+'.npz'),pin)) as raw:
                ids=raw['ids']
            parts=[]
            for path_root in (base.ROOT,model.old.ROOT,source.states.ROOT,ROOT):
                with np.load(path_root/path) as f:
                    np.testing.assert_array_equal(f['ids'],ids)
                    parts.append(f['pred'])
            truth=base.targets(answer,prior.SITES,site,k)
            panel[j]=base.old.rank.losses(np.concatenate(parts),truth,spec).mean(0)
        old_file=source.states.ROOT/'scores'/(site+'.npy')
        original=np.load(checked(old_file,earlier['participant'][site]))
        np.testing.assert_allclose(panel[:,keys['previous']],original,rtol=0.,atol=2.e-14)
        path=folder/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        sums[site]=digest(path)
        row=scores(i,site,panel,names,keys,sampled,historical[site])
        output[site]=row
        print('Scored',site,{k:round(r['percent'],6) for k,r in row.items()},pressure(),flush=True)
    report=dict(study=960,lock=lock,twins=twins,parents=source.PINS,pairs=pins,methods=methods,
                sites=output,participant=sums,decision=decision(output),previous=source.REPORT,
                earlier=base.EARLIER,rss=pressure())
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
    lock,twins,*pins=sys.argv[1:]
    print('Saved',score(lock,twins,pins))
