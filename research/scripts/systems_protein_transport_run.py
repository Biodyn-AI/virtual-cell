"""Historical study 845. Authenticate study 831's inputs, issue, refit and assess."""
import csv
import gzip
import json
import sys

import numpy as np

from scripts import five_expected_rank as rank
from scripts import five_expected_rank_run as prior
from scripts import systems_protein_transport as model
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write
from scripts.repeat_percentile_score import percentile


ROOT=prior.BASE/'2026-12-19-systems-protein-transport'
PLAN='docs/systems_protein_transport_plan.md'
PLAN_PIN='029e54cf36b276392fb77e0282717f91675202ed5584c118cf539568c20d3fc2'
ORIGINAL='80a439e030d7713cfc339f0bc0425e6cfc4e282db3ca10fc94e3810f77b28ee2'
OLD_LOCK='6cb91a98b1c4c6ac80dd646aa8990963911d96b0acde9be8552e4b43691a026e'
OLD_DIRECT='d1b5f1c44bb02a4e460bdc593c28545c9f20e4251e84fc1c35b9cf54f2faf6b6'
OLD_FORECASTS='bdd9e9b3d434e4d4adeca9259ca378f2d47c7439e734e2430a73988fd6cd78b3'
OLD_LOSSES='ba01a9bd86730a905ed6caad59d84b49c3a31f703a14cd9c397cdea6be41eafa'
CONTROLS=('expected_full','transport_unpriced','transport_forced','transport_marginal','transport_broken')


def authenticated(lock):
    checked(prior.REPO/PLAN,PLAN_PIN)
    for row in checked(ROOT/'frozen.sha256',lock).read_text().splitlines():
        pin,name=row.split('  ',1)
        checked(ROOT/name,pin)
    for name,pin in read(ROOT/'program.json').items():
        checked(prior.REPO/name,pin)
    checked(prior.ROOT/'SHA256SUMS',ORIGINAL)
    return prior.authenticated(OLD_LOCK)


def groups(labels,names,spec):
    old=prior.groups(labels,names,spec)
    j=labels.index(model.METHODS[-1])
    a,b=spec[:,:2].astype(int).T
    masks=dict(full=np.arange(len(names))!=j,eligible=(a!=j)&(b!=j),prior831=b<362,singles=(a==b)&(a!=j))
    fields={k:np.flatnonzero(mask) for k,mask in masks.items()}
    for key in ('old','original506','public','conventional','combined'):
        fields[key]=old[key]
    for key in ('support',*rank.METHODS,*model.METHODS[:-1]):
        fields[key]=np.asarray([labels.index(key)])
    return fields


def verdict(reports):
    def qualify(keys):
        sites=[]
        losses=[]
        for site,records in reports.items():
            runs=[rows for key in keys for rows in records[key].values()]
            if len(runs)==2*len(keys) and all(min(row['gain'],row['interval97_5'][0],
                *row['leave_one_gain'])>0 for row in runs):
                sites.append(site)
            if any(row['interval97_5'][1]<0 for row in runs):
                losses.append(site)
        return len(sites)>=2 and not losses,sites,losses
    history,hits,losses=qualify(('full',))
    attribution,controlled,adverse=qualify(('full',*CONTROLS))
    return dict(historical=history,attribution=attribution,sites=hits,losses=losses,
                controlled=controlled,adverse=adverse)


def design(old,extra,terms):
    n=len(old)
    check(old.shape==(n,6,199) and extra.shape==(n,6,25) and terms.shape==(n,6,8,7),'Unmatched feature rows')
    return np.concatenate([old,extra,terms.reshape(n,6,56)],axis=2)


def direct(sites,lock):
    """Use only the original signed input rows, direct kernels and pre-regression designs."""
    prior.verify_issue('direct',sites,OLD_DIRECT,OLD_LOCK)
    release=prior.release('kernel_transfer','predicted')
    note=read(release('direct.json'))
    check(note['inputs']==prior.MANIFEST and read(release('model.json'))['modes']==prior.MODES,
          'Wrong count-probability order')
    folder=ROOT/'direct'
    folder.mkdir()
    entries={}
    checks={}
    cells=0
    for site,people in sites.items():
        pressure()
        entries[site]={}
        checks[site]={}
        check(list(note['sites'][site])==list(people),'Reordered historical person')
        for person,pin in people.items():
            name=person+'.npz'
            source=checked(prior.BANK/'inputs'/name,pin)
            packet=checked(release('direct/'+name),note['sites'][site][person]['digest'])
            with np.load(source) as raw,np.load(packet) as kernels:
                ids=raw['ids']
                np.testing.assert_array_equal(kernels['ids'],ids)
                check(len(set(ids))==len(ids)==len(raw['query']) and 256<=len(ids)<=768,'Wrong cells')
                values,terms,stats=model.transform(raw['x'],raw['y'],raw['query'],kernels['kernels'][0])
                with (folder/name).open('xb') as f:
                    np.savez(f,ids=ids,values=values,terms=terms)
                entries[site][person]=digest(folder/name)
                checks[site][person]=stats
                cells+=len(ids)
        print('Issued direct',site,cells,pressure(),flush=True)
    check(cells==107323,'Historical query count mismatch')
    return write(ROOT/'direct.json',dict(study=845,lock=lock,cells=cells,sites=entries,
                                         source=OLD_DIRECT,checks=checks))


def verified(phase,sites,pin,lock):
    note=read(checked(ROOT/(phase+'.json'),pin))
    check(note['study']==845 and note['lock']==lock and list(note['sites'])==prior.SITES
          and note['cells']==107323,'Invalid receipt')
    for s,people in sites.items():
        check(list(note['sites'][s])==list(people),'Unexpected person order')
        for person,d in note['sites'][s].items():
            checked(ROOT/phase/(person+'.npz'),d)
    return note


def features(person):
    name=person+'.npz'
    with np.load(prior.ROOT/'direct'/name) as original,np.load(ROOT/'direct'/name) as new:
        return design(original['previous'],original['extra'],new['terms']),new['values'],new['ids']


def fit(sites,pin,lock):
    verified('direct',sites,pin,lock)
    prior.verify_issue('direct',sites,OLD_DIRECT,OLD_LOCK)
    prior.verify_issue('forecasts',sites,OLD_FORECASTS,OLD_LOCK)
    reader=prior.load_module(prior.BANK/'read_targets.py',prior.READER)
    grams={}
    for site,people in sites.items():
        pressure()
        block=np.zeros((6,281,281))
        for person in people:
            x,_,_=features(person)
            block+=rank.moments(x,percentile(reader.read_targets(site,person)))
        grams[site]=block/len(people)
    folder=ROOT/'forecasts'
    folder.mkdir()
    entries={}
    controls={}
    for site,people in sites.items():
        pressure()
        weights,error=model.fit(grams,site)
        masked=dict(grams)
        masked[site]=np.full_like(grams[site],np.nan)
        np.testing.assert_array_equal(weights,model.fit(masked,site)[0])
        entries[site]={}
        gap=0.
        for person in people:
            x,direct,ids=features(person)
            predicted=rank.predict(x,weights)
            name=person+'.npz'
            with np.load(prior.ROOT/'forecasts'/name) as old:
                check(list(old['names'])==list(rank.METHODS),'Original calibration changed')
                gap=max(gap,float(abs(predicted[0]-old['pred'][-1]).max()))
                check(gap<2.e-12,'Original calibration not reproduced')
            with (folder/name).open('xb') as f:
                np.savez(f,pred=np.concatenate([direct[None],predicted[1:]]),names=model.METHODS,ids=ids)
            entries[site][person]=digest(folder/name)
        path=ROOT/(site+'_weights.npy')
        with path.open('xb') as out:
            np.save(out,weights)
        controls[site]=dict(replay=gap,gradient=error,weights=digest(path))
        print('Issued calibration',site,gap,pressure(),flush=True)
    return write(ROOT/'forecasts.json',dict(study=845,lock=lock,cells=107323,methods=list(model.METHODS),
        direct=pin,sites=entries,checks=controls))


def totals(sites,pin,lock):
    note=verified('forecasts',sites,pin,lock)
    prior.verify_issue('forecasts',sites,OLD_FORECASTS,OLD_LOCK)
    old=read(checked(prior.ROOT/'losses.json',OLD_LOSSES))
    reader=prior.load_module(prior.BANK/'read_targets.py',prior.READER)
    earlier=prior.roster()
    check(old['labels']==earlier and old['forecasts']==OLD_FORECASTS,'Wrong earlier losses')
    labels=earlier+list(model.METHODS)
    names,spec=rank.field(labels)
    matched=groups(labels,names,spec)['prior831']
    check([names[j] for j in matched]==rank.field(earlier)[0],'Earlier field changed')
    banks=[prior.release(s,'frozen') for s in prior.RANKS]
    folder=ROOT/'losses'
    folder.mkdir()
    counts={}
    for site,people in sites.items():
        pressure()
        path=folder/(site+'.npy')
        costs=np.lib.format.open_memmap(path,mode='w+',dtype=float,shape=(len(people),6,len(names)))
        saved=old['sites'][site]
        baseline=np.load(checked(prior.ROOT/'losses'/path.name,saved['losses']),mmap_mode='r')
        gap=0.
        for i,(person,value) in enumerate(people.items()):
            previous,y=prior.recover(reader,site,person,value,banks,earlier)
            file=person+'.npz'
            with np.load(ROOT/'forecasts'/file) as extra,np.load(prior.BANK/'inputs'/file) as source:
                np.testing.assert_array_equal(extra['ids'],source['ids'])
                check(list(extra['names'])==list(model.METHODS),'Transport order mismatch')
                pred=np.concatenate([previous,extra['pred']])
            check(pred.shape==(len(labels),len(y),6) and 0<=pred.min()<=pred.max()<=1,'Invalid rank bank')
            cost=rank.losses(pred,y,spec)
            gap=max(gap,float(abs(cost[:,matched]-baseline[i]).max()))
            check(gap<2.e-14,'Original participant loss changed')
            for j in [361,362,370,len(labels),len(names)-1,17731,100001]:
                a,b,w=spec[j]
                exact=((w*pred[int(a)]+(1-w)*pred[int(b)]-y)**2).mean(0)
                np.testing.assert_allclose(cost[:,j],exact,rtol=0.,atol=2.e-14)
            costs[i]=cost
        costs.flush()
        avg=costs.mean(0)
        del costs,baseline
        complete=np.vstack([avg.mean(0),avg])
        points=folder/(site+'_points.npy')
        previous=np.load(checked(prior.ROOT/'losses'/points.name,saved['points']))
        gap=max(gap,float(abs(complete[:,matched]-previous).max()))
        check(gap<2.e-14,'Earlier point recomputation failed')
        with points.open('xb') as f:
            np.save(f,complete)
        counts[site]=dict(people=len(people),losses=digest(path),points=digest(points),
                          gap=gap,checked=len(matched),count=len(names))
        print('Checked',site,len(matched),gap,pressure(),flush=True)
    return write(ROOT/'losses.json',dict(study=845,lock=lock,labels=labels,forecasts=pin,
                controls=note['checks'],sites=counts,original=OLD_LOSSES))


def assess(matrix,names,fields,compare,levels):
    records={}
    j=names.index(model.METHODS[-1])
    for key in levels:
        ids=fields[key]
        selected=np.ascontiguousarray(matrix[:,np.r_[ids,j]])
        subset=[names[k] for k in ids]+[model.METHODS[-1]]
        primary=compare(selected,subset,protocol=845)
        runs={'16384':primary}
        if (key=='full' and primary['gain']>0) or (key in CONTROLS and '65536' in records['full']):
            runs['65536']=compare(selected,subset,draws=65536,protocol=845)
        records[key]=runs
    return records


def score(sites,pin,lock):
    receipt=read(checked(ROOT/'losses.json',pin))
    labels=prior.roster()+list(model.METHODS)
    check(receipt['study']==845 and receipt['lock']==lock and labels==receipt['labels'],
          'Incorrect score inventory')
    names,spec=rank.field(labels)
    fields=groups(labels,names,spec)
    compare=prior.load_module(prior.release('support','frozen')('fast.py'),prior.FAST).contrast
    results={}
    for site,people in sites.items():
        pressure()
        record=receipt['sites'][site]
        path=checked(ROOT/'losses'/(site+'.npy'),record['losses'])
        table=np.load(path,mmap_mode='r')
        check(table.shape==(len(people),6,len(names)),'Mismatched loss axis')
        entries={'all':assess(table.mean(1),names,fields,compare,list(fields))}
        for key in ('full','combined',*CONTROLS):
            row=entries['all'][key]['16384']
            print(site,key,row['winner'],row['percent'],row['interval97_5'],pressure(),flush=True)
        for j,marker in enumerate(prior.TARGETS):
            entries[marker]=assess(table[:,j,:],names,fields,compare,['full','combined'])
        del table
        results[site]=entries
        write(ROOT/(site+'_comparisons.json'),entries)
    decision=verdict({s:v['all'] for s,v in results.items()})
    report=dict(study=845,lock=lock,losses=pin,methods=labels,field=len(names),decision=decision,
                sites=results,checks=receipt['controls'],verified=receipt['sites'],rss_bytes=pressure())
    path=ROOT/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
    with (ROOT/'summary.csv').open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['site','endpoint','comparison','draws','winner','rank','field_rivals',
            'model_mse','rival_mse','absolute_gain','worst_omission','gain_pct','low_pct_97_5','high_pct_97_5'])
        for site,entries in results.items():
            for endpoint,records in entries.items():
                for key,runs in records.items():
                    for draws,r in runs.items():
                        writer.writerow([site,endpoint,key,draws,r['winner'],r['rank'],r['competitors'],r['loss'],
                            r['rival_loss'],r['gain'],min(r['leave_one_gain']),r['percent'],
                            *r['percent_uncertainty']['interval97_5']])
    return digest(path)


if __name__=='__main__':
    phase,lock,*pins=sys.argv[1:]
    sites=authenticated(lock)
    execute={'direct':direct,'fit':fit,'totals':totals,'score':score}[phase]
    print('Issued',phase,execute(sites,*pins,lock),flush=True)
