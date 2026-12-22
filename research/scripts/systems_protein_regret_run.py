"""Study 855. Paired historical exclusions with query answers confined to assessment."""
import csv
import gzip
import json
import sys
import numpy as np

from scripts import five_expected_rank as rank
from scripts import five_expected_rank_run as prior
from scripts import systems_protein_transport_run as recent
from scripts import systems_protein_regret as model
from scripts import systems_protein_regret_fit as learner
from scripts import systems_protein_regret_replay as source
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write
from scripts.repeat_percentile_projection import project

ROOT=source.ROOT
FEATURES='dd6458f88c4d98daaabd04b7903cfc3497209dd16e803b09f585b6ec95718ae2'
LOCK845='7d689c56b98f64a3b72a2d2b1e6bfef6b16098a6b507e4c20b472dd492d05a59'
OLD_FORECASTS='7b25b10a4366b0b36f4c389e46d5a62c50b35270898befb370a52fd8687446b5'
OLD_LOSSES='94e0741ff0babcb937ea3c9e4f46552ea6e7a01530d6a60e9567032d82364e30'
ARCHIVE='5f728e33efed3f8756f6197617fbf4561186c1f428db73c296951778ee98d159'


def authenticated(pin):
    for line in checked(ROOT/'frozen.sha256',pin).read_text().splitlines():
        sha,key=line.split('  ',1)
        checked(ROOT/key,sha)
    for key,sha in read(ROOT/'program.json').items():
        checked(prior.REPO/key,sha)
    return source.authenticated(FEATURES)


def issue(sites,pin,lock):
    """No historical query outcomes or previous calibrated query predictors."""
    meta=read(checked(ROOT/'replay.json',pin))
    check(meta['feature_lock']==FEATURES and list(meta['sites'])==prior.SITES and meta['cells']==107323,
          'Incorrect feature inventory')
    folder=ROOT/'forecasts'
    folder.mkdir()
    stats={}
    for site,people in sites.items():
        check(list(meta['sites'][site])==list(people),'Reordered historical person')
        path=checked(ROOT/'features'/(site+'_grams.npz'),meta['checks'][site]['grams'])
        with np.load(path) as arrays:
            stats[site]=tuple(arrays[k] for k in ('gram','rotated','directions'))
    entries={}
    checks={}
    cells=0
    for pair in model.PAIRS:
        pressure()
        common,proof=learner.train(stats,pair)
        corrupt={k:tuple(np.full_like(x,np.nan) for x in v) if k in pair else v for k,v in stats.items()}
        recovered,again=learner.train(corrupt,pair)
        np.testing.assert_array_equal(common,recovered)
        check(again==proof,'Held pair entered minimax fit')
        for site in pair:
            adapted=learner.personalize(common,stats[site])
            path=folder/(site+'_coefficients.npz')
            with path.open('xb') as f:
                np.savez(f,global_weights=common,adapted=adapted)
            checks[site]=dict(held=list(pair),proof=proof,weights=digest(path))
            entries[site]={}
            for person,input_pin in sites[site].items():
                name=person+'.npz'
                src=checked(prior.BANK/'inputs'/name,input_pin)
                member=checked(ROOT/'features'/name,meta['sites'][site][person])
                with np.load(member) as block,np.load(src) as raw:
                    ids=raw['ids']
                    np.testing.assert_array_equal(block['ids'],ids)
                    scores=block['p']
                    z=model.features(raw['query'],scores,block['state'],block['variance'])
                forecast=scores[3]+np.einsum('nmd,kmd->knm',z,adapted)
                estimates=np.concatenate([scores,np.stack([project(m) for m in forecast])])
                check(estimates.shape==(26,len(ids),6) and 0<=estimates.min()<=estimates.max()<=1
                      and np.max(abs(estimates.mean(1)-.5))<2.e-12,'Invalid issued rank estimates')
                with (folder/name).open('xb') as out:
                    np.savez(out,pred=estimates,ids=ids,names=model.METHODS)
                entries[site][person]=digest(folder/name)
                cells+=len(ids)
            print('Issued fit',site,proof['training'],max(r['gap'] for r in proof['checks']),pressure(),flush=True)
    check(cells==107323,'Incomplete prediction bank')
    return write(ROOT/'forecasts.json',dict(study=855,lock=lock,methods=model.METHODS,
                 checks=checks,cells=cells,sites=entries,replay=pin))


def verify_issue(sites,pin,lock):
    record=read(checked(ROOT/'forecasts.json',pin))
    check(record['study']==855 and record['lock']==lock and record['cells']==107323
          and tuple(record['methods'])==model.METHODS and list(record['sites'])==prior.SITES,'Mixed forecasts')
    for s,people in sites.items():
        check(list(record['sites'][s])==list(people),'Inconsistent order')
        checked(ROOT/'forecasts'/(s+'_coefficients.npz'),record['checks'][s]['weights'])
        for person,sha in record['sites'][s].items():
            checked(ROOT/'forecasts'/(person+'.npz'),sha)
    return record


def fields(labels,names,spec):
    old=recent.groups(labels,names,spec)
    j=labels.index(model.NOMINEE)
    a,b=spec[:,:2].astype(int).T
    refs=(*prior.support.SOURCES,*prior.PUBLIC,*prior.CONVENTIONAL,'expected_joint','expected_local',
          'transport_direct',*model.METHODS)
    allowed=np.isin(labels,refs)
    check(len(labels)==397 and j==396 and allowed.sum()==69,'Wrong comparison field')
    rival=np.arange(len(names))!=j
    groups=dict(full=rival,references=allowed[a]&allowed[b]&rival,eligible=(a!=j)&(b!=j),
                prior845=b<371,singles=(a==b)&rival)
    subsets={k:np.flatnonzero(mask) for k,mask in groups.items()}
    for key in ('prior831','old','original506','public','conventional','combined'):
        subsets[key]=old[key]
    for key in labels[353:-1]:
        subsets[key]=np.asarray([labels.index(key)])
    return subsets


def placement(labels):
    names,spec=rank.field(labels)
    subset=fields(labels,names,spec)
    old=subset['prior845']
    check([names[i] for i in old]==rank.field(labels[:371])[0],'Reordered historical pairs')
    added=np.setdiff1d(np.arange(len(names)),old)
    return names,spec,subset,old,added


def old_receipt():
    checked(recent.ROOT/'SHA256SUMS',ARCHIVE)
    old=read(checked(recent.ROOT/'losses.json',OLD_LOSSES))
    check(old['lock']==LOCK845 and old['forecasts']==OLD_FORECASTS and len(old['labels'])==371,
          'Incorrect earlier archive')
    return old


def totals(sites,pin,lock):
    """Only now access query outcomes. Write only the additional columns."""
    issue=verify_issue(sites,pin,lock)
    previous=old_receipt()
    check(recent.authenticated(LOCK845)==sites,'Historical input mismatch')
    recent.verified('forecasts',sites,OLD_FORECASTS,LOCK845)
    prior.verify_issue('forecasts',sites,recent.OLD_FORECASTS,recent.OLD_LOCK)
    earlier=prior.roster()
    check(previous['labels']==earlier+list(recent.model.METHODS),'Prior model order changed')
    labels=previous['labels']+list(model.METHODS)
    names,spec,_,legacy,added=placement(labels)
    banks=[prior.release(s,'frozen') for s in prior.RANKS]
    target=prior.load_module(prior.BANK/'read_targets.py',prior.READER)
    folder=ROOT/'losses'
    folder.mkdir()
    records={}
    for site,people in sites.items():
        pressure()
        path=folder/(site+'.npy')
        base=previous['sites'][site]
        saved=np.load(checked(recent.ROOT/'losses'/path.name,base['losses']),mmap_mode='r')
        costs=np.lib.format.open_memmap(path,mode='w+',dtype=float,shape=(len(people),6,len(added)))
        gap=0.
        for i,(person,value) in enumerate(people.items()):
            forecasts,y=prior.recover(target,site,person,value,banks,earlier)
            key=person+'.npz'
            with np.load(ROOT/'forecasts'/key) as latest,np.load(recent.ROOT/'forecasts'/key) as old:
                check(list(old['names'])==previous['labels'][362:] and tuple(latest['names'])==model.METHODS,
                      'Method alignment error')
                np.testing.assert_array_equal(latest['ids'],old['ids'])
                p=np.concatenate([forecasts,old['pred'],latest['pred']])
            check(p.shape==(397,len(y),6) and 0<=p.min()<=p.max()<=1,'Invalid rank bank')
            cost=rank.losses(p,y,spec)
            gap=max(gap,float(abs(cost[:,legacy]-saved[i]).max()))
            check(gap<2.e-14,'Prior participant loss changed')
            for j in [371,396,added[26],added[len(added)//2],len(names)-1]:
                a,b,t=spec[j]
                exact=((t*p[int(a)]+(1-t)*p[int(b)]-y)**2).mean(0)
                np.testing.assert_allclose(cost[:,j],exact,rtol=0.,atol=2.e-14)
            costs[i]=cost[:,added]
        costs.flush()
        avg=costs.mean(0)
        del costs,saved
        points=folder/(site+'_points.npy')
        with points.open('xb') as out:
            np.save(out,np.vstack((avg.mean(0),avg)))
        records[site]=dict(losses=digest(path),points=digest(points),gap=gap,people=len(people))
        print('Replayed earlier losses',site,len(legacy),gap,pressure(),flush=True)
    return write(ROOT/'losses.json',dict(study=855,lock=lock,forecasts=pin,prior=OLD_LOSSES,
                 labels=labels,sites=records,checks=issue['checks'],added=len(added),count=len(names)))


def panel(original,new,legacy,added,endpoint):
    joined=np.empty((len(new),len(legacy)+len(added)))
    for table,ids in ((original,legacy),(new,added)):
        joined[:,ids]=table[:,endpoint-1,:] if endpoint else table.mean(1)
    return joined


def assess(matrix,names,subsets,compare,levels):
    records={}
    j=names.index(model.NOMINEE)
    def row(k,size):
        ids=subsets[k]
        x=np.ascontiguousarray(matrix[:,np.r_[ids,j]])
        return compare(x,[names[i] for i in ids]+[model.NOMINEE],draws=size,protocol=855)
    for key in levels:
        records[key]={'16384':row(key,16384)}
    if any(records[k]['16384']['gain']>0 for k in ('full','references')):
        for k in ('full','references',*model.CONTROLS):
            if k in records:
                records[k]['65536']=row(k,65536)
    return records


def verdict(reports):
    def rule(keys):
        sites=[]
        losses=[]
        for site,records in reports.items():
            runs=[row for key in keys for row in records[key].values()]
            if len(runs)==2*len(keys) and all(min(row['gain'],row['interval97_5'][0],
                *row['leave_one_gain'])>0 for row in runs):
                sites.append(site)
            if any(row['interval97_5'][1]<0 for row in runs):
                losses.append(site)
        pairs=[list(pair) for pair in model.PAIRS if set(pair)<=set(sites)]
        return dict(passes=bool(pairs) and not losses,sites=sites,pairs=pairs,losses=losses)
    return dict(historical=rule(('full','references')),references=rule(('references',)),
                attribution=rule(('full','references',*model.CONTROLS)))


def score(sites,pin,lock):
    receipt=read(checked(ROOT/'losses.json',pin))
    previous=old_receipt()
    labels=previous['labels']+list(model.METHODS)
    check(receipt['study']==855 and receipt['lock']==lock and labels==receipt['labels'],
          'Incorrect score inventory')
    names,spec,subsets,legacy,added=placement(labels)
    compare=prior.load_module(prior.release('support','frozen')('fast.py'),prior.FAST).contrast
    results={}
    for site,people in sites.items():
        pressure()
        record=receipt['sites'][site]
        old=previous['sites'][site]
        original=np.load(checked(recent.ROOT/'losses'/(site+'.npy'),old['losses']),mmap_mode='r')
        new=np.load(checked(ROOT/'losses'/(site+'.npy'),record['losses']),mmap_mode='r')
        check(new.shape==(len(people),6,len(added)) and original.shape==(len(people),6,len(legacy)),
              'Wrong participant count')
        entries={}
        for i,endpoint in enumerate(('all',*prior.TARGETS)):
            scores=panel(original,new,legacy,added,i)
            keys=['full','references','combined'] if i else list(subsets)
            entries[endpoint]=assess(scores,names,subsets,compare,keys)
            del scores
            for key in (('full','references') if i else ('full','references','combined',*model.CONTROLS)):
                row=entries[endpoint][key]['16384']
                print(site,endpoint,key,row['winner'],row['percent'],row['interval97_5'],pressure(),flush=True)
        del original,new
        results[site]=entries
        write(ROOT/(site+'_comparisons.json'),entries)
    decision=verdict({s:v['all'] for s,v in results.items()})
    report=dict(study=855,lock=lock,losses=pin,methods=labels,field=len(names),decision=decision,
                sites=results,checks=receipt['checks'],verified=receipt['sites'],rss_bytes=pressure())
    path=ROOT/'comparisons.json.gz'
    with path.open('xb') as out:
        out.write(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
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
    phase,lock,pin=sys.argv[1:]
    sites=authenticated(lock)
    execute={'issue':issue,'totals':totals,'score':score}[phase]
    print('Issued',phase,execute(sites,pin,lock),flush=True)
