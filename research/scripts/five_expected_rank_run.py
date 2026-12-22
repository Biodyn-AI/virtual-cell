"""Historical pilot 831. Authenticate, issue, calibrate by held cohort, then score."""
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from scripts import five_expected_rank as model
from scripts import repeat_five_support as support
from scripts.repeat_five_hybrid import PUBLIC
from scripts.repeat_percentile_score import percentile


REPO=Path(__file__).resolve().parents[1]
BASE=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses')
ROOT=BASE/'2026-12-19-five-expected-rank'
BANK=BASE/'2026-12-17-five-bank'
PLAN='docs/five_expected_rank_plan.md'
PLAN_PIN='d92fe067797fbb40f173507808ada6335b7257b678ecb058222aa47124d6c564'
MANIFEST='6de6fcfca6fda42aee45db1cd72fd0a1b179fdea294e3a0e313d926c80c07399'
READER='8346645107c4be624401de780fa127ec0dcc4233fb05fb126fe984fbe252d372'
FAST='f16d60f01924d0e62bcfc68af5852b4927bef8cde596ff8c0ce8cce44cc35b5e'
ORIGINAL='b799553a4432900b5df631405733537399b4709fad9c75fd74c6d94dd5226c25'
SITES=['Stanford','Berlin','Miami','Melbourne','CAVA','Immuno']
TARGETS=['CD4','CD8','CD14','CD19','CD56','CD45RA']
CONVENTIONAL=('constant','individual_ridge','pooled_ridge','extra_2','extra_8','forest_2','forest_8','boost_3','boost_6')
RANKS='slopes rank_levels ordinal rerank reconcile moments sweep schedule cumulative diversity support'.split()
METHODS=model.METHODS
MODES=['joint','raw','learned','linear','pooled','rotated']


def check(ok,why):
    if not ok:
        raise ValueError(why)


def pressure():
    while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
        time.sleep(15)
    used=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(used<2_850_000_000,'Memory limit')
    return used


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked(path,pin):
    check(not path.is_symlink() and digest(path)==pin,'Changed file '+path.name)
    return path


def read(path):
    return json.loads(path.read_bytes())


def write(path,record):
    with path.open('x') as out:
        print(json.dumps(record,allow_nan=False,indent=2),file=out)
    return digest(path)


def load_module(path,pin):
    spec=importlib.util.spec_from_file_location('verified_'+path.stem,checked(path,pin))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def groups(labels,names,spec):
    j=labels.index('expected_full')
    a,b=np.asarray(spec[:,:2],int).T
    same=a==b
    def within(keys):
        inside=np.isin(labels,keys)
        return inside[a]&inside[b]
    masks=dict(full=np.arange(len(names))!=j,eligible=(a!=j)&(b!=j),old=b<354,
               original506=(b<353)|((b==353)&same),singles=same&(a!=j),
               public=within(PUBLIC[:8]),conventional=within(CONVENTIONAL),
               combined=within(CONVENTIONAL+PUBLIC))
    sets={k:np.flatnonzero(mask) for k,mask in masks.items()}
    for key in ('support',*METHODS[:-1]):
        sets[key]=np.asarray([labels.index(key)])
    return sets


def verdict(reports):
    def passing(site,key):
        series=reports[site][key]
        return set(series)=={'16384','65536'} and all(min(row['gain'],row['interval97_5'][0],
                *row['leave_one_gain'])>0 for row in series.values())

    def check_fields(fields):
        hits=[s for s in reports if all(passing(s,k) for k in fields)]
        losses=[s for s,r in reports.items() if any(v['interval97_5'][1]<0
                for k in fields for v in r[k].values())]
        return len(hits)>=2 and not losses,hits,losses

    history,hits,losses=check_fields(('full',))
    attribution,controlled,adverse=check_fields(('full','support','expected_rotated'))
    return dict(historical=history,attribution=attribution,sites=hits,losses=losses,
                controlled=controlled,adverse=adverse)


def release(study,stage):
    scope=read(REPO/'results'/('repeat_five_'+study+'_recovery.json'))
    parent=Path(scope['working'])
    check(parent.parent==BASE and parent.name.endswith('-five-'+study.replace('_','-')),'Wrong historical archive')
    origin=scope[stage]
    ledger=checked(parent/(stage+'.sha256'),origin['release'])
    files={name:pin for pin,name in (r.split('  ',1) for r in ledger.read_text().splitlines())}
    check(len(files)==origin['files'],'Unexpected manifest length')
    def member(key):
        return checked(parent/key,files[key])
    return member


def authenticated(lock):
    checked(REPO/PLAN,PLAN_PIN)
    root=checked(ROOT/'frozen.sha256',lock)
    for line in root.read_text().splitlines():
        pin,name=line.split('  ',1)
        checked(ROOT/name,pin)
    for name,pin in read(ROOT/'program.json').items():
        checked(REPO/name,pin)
    roster=read(checked(BANK/'manifest.json',MANIFEST))
    check(roster['targets']==TARGETS and list(roster['sites'])==SITES and
          sum(map(len,roster['sites'].values()))==140,'Historical cohort mismatch')
    return roster['sites']


def direct(sites,lock):
    kernel=release('kernel_transfer','predicted')
    probe=release('refined_kernel','historical')
    context=release('support','predicted')
    earlier=release('slopes','predicted')
    curves=read(kernel('direct.json'))
    recorded=read(probe('issued.json'))
    check(curves['inputs']==MANIFEST==read(context('direct.json'))['inputs']
          and read(kernel('model.json'))['modes']==MODES,'Wrong distribution or baseline order')
    result=ROOT/'direct'
    result.mkdir()
    entries={}
    count=0
    for site,people in sites.items():
        check(list(curves['sites'][site])==list(people),'Wrong ordering')
        pressure()
        labels=[]
        for key,pin in people.items():
            with np.load(checked(BANK/'inputs'/(key+'.npz'),pin)) as archive:
                labels.append(archive['y'])
        rng=np.random.default_rng(533)
        order=np.stack([rng.permutation(128) for _ in people]).reshape(-1,4,32).transpose(1,0,2)

        def folds():
            for fold,indices in enumerate(order):
                name=f'{site}_{fold}.npz'
                with np.load(checked(probe(name),recorded['files'][name]['sha256'])) as f:
                    np.testing.assert_array_equal(f['omit'],indices)
                    check(str(f['model'])==recorded['model'],'Held calibration model changed')
                    yield indices,f['outer']

        weights=model.reference_fit(np.stack(labels),folds())
        entries[site]={}
        for i,(key,pin) in enumerate(people.items()):
            name='direct/'+key+'.npz'
            packet=checked(kernel(name),curves['sites'][site][key]['digest'])
            with np.load(packet) as bank, np.load(context(name)) as base, \
                    np.load(earlier('design/'+key+'.npz')) as original, \
                    np.load(checked(BANK/'inputs'/(key+'.npz'),pin)) as inputs:
                ids=inputs['ids']
                check(len(set(ids))==len(ids) and 256<=len(ids)<=768,'Altered query identities')
                for other in (base,original,bank):
                    np.testing.assert_array_equal(ids,other['ids'])
                check(tuple(base['names'])==support.SOURCES,'Wrong direct rank estimates')
                p=base['p']
                previous=support.features(original['x'],p,base['context'])
                anchor=np.mean([p[support.SOURCES.index(k)] for k in (
                        'schedule_direct','sweep_direct','cumulative_direct')],axis=0)-.5
                values,extra=model.transform(bank['kernels'],labels[i],weights[i],anchor)
                check(previous.shape==(len(ids),6,199) and extra.shape==(len(ids),6,25),'Wrong feature block')
                dest=result/(key+'.npz')
                with dest.open('xb') as f:
                    np.savez(f,previous=previous,extra=extra,values=values,local=weights[i])
                entries[site][key]=digest(dest)
                count+=len(ids)
        print('Issued direct',site,count,pressure(),flush=True)
    check(count==107323,'Historical support mismatch')
    return write(ROOT/'direct.json',dict(study=831,lock=lock,cells=count,sites=entries))


def verify_issue(name,sites,pin,lock):
    receipt=read(checked(ROOT/(name+'.json'),pin))
    check(receipt['study']==831 and receipt['lock']==lock and
          list(receipt['sites'])==SITES and receipt['cells']==107323,'Invalid issue')
    for s,people in sites.items():
        check(list(receipt['sites'][s])==list(people),'Wrong observation order')
        for k,value in receipt['sites'][s].items():
            checked(ROOT/name/(k+'.npz'),value)
    return receipt


def features(key):
    with np.load(ROOT/'direct'/(key+'.npz')) as f:
        return model.extend(f['previous'],f['extra']),f['values']


def fit(sites,pin,lock):
    verify_issue('direct',sites,pin,lock)
    target=load_module(BANK/'read_targets.py',READER)
    old=release('support','frozen')
    grams={}
    peak=0.
    with np.load(old('moments.npz')) as saved:
        for site,people in sites.items():
            pressure()
            block=np.zeros((6,250,250))
            for key in people:
                x,_=features(key)
                block+=model.moments(x,percentile(target.read_targets(site,key)))
            grams[site]=block/len(people)
            ids=np.r_[:199,249]
            prior=grams[site][:,ids,:][:,:,ids]
            peak=max(peak,float(abs(prior-saved[site]).max()))
            check(peak<2.e-14,'Original rank calibration moments changed')
    print('Replayed historical moments',peak,pressure(),flush=True)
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
        max_gap=0.
        for key in people:
            x,values=features(key)
            fitted=model.predict(x,weights)
            with np.load(old('forecasts/'+key+'.npz')) as previous:
                check(previous['names'][-1]=='support','Missing support forecast')
                max_gap=max(max_gap,float(np.max(abs(fitted[0]-previous['pred'][-1]))))
                check(max_gap<2.e-12,'Unmatched no-additions control')
            path=folder/(key+'.npz')
            with path.open('xb') as f:
                np.savez(f,pred=np.concatenate([values,fitted[1:]]),names=METHODS)
            entries[site][key]=digest(path)
        controls[site]=dict(replay=max_gap,gradient=error)
        path=ROOT/(site+'_weights.npy')
        with path.open('xb') as f:
            np.save(f,weights)
        controls[site]['weights']=digest(path)
        print('Issued calibration',site,max_gap,pressure(),flush=True)
    deployment,error=model.fit(grams,None)
    with (ROOT/'all_weights.npy').open('xb') as f:
        np.save(f,deployment)
    return write(ROOT/'forecasts.json',dict(study=831,lock=lock,cells=107323,methods=list(METHODS),
        direct=pin,sites=entries,checks=controls,deployment=digest(ROOT/'all_weights.npy'),gradient=error))


def recover(reader,site,key,pin,banks,labels):
    with np.load(checked(BANK/'inputs'/(key+'.npz'),pin)) as archive:
        ids=archive['ids']
    names=[]
    columns=[]
    for bank in banks:
        with np.load(bank('forecasts/'+key+'.npz')) as archive:
            np.testing.assert_array_equal(archive['ids'],ids)
            names.extend(archive['names'].tolist())
            columns.append(archive['pred'])
    with np.load(ROOT/'forecasts'/(key+'.npz')) as archive:
        names.extend(archive['names'].tolist())
        columns.append(archive['pred'])
    p=np.concatenate(columns)
    check(names==labels and p.shape==(362,len(ids),6) and 0<=p.min()<=p.max()<=1,
          'Unmatched historical predictions')
    return p,percentile(reader.read_targets(site,key))


def prior_indices(labels,names):
    # Study 506 excluded pairs containing its nominee. Its own forecast was last.
    legacy=model.field(labels[:353])[0]+['support']
    lookup={name:i for i,name in enumerate(names)}
    return [lookup[k] for k in legacy]


def verify_points(reader,site,names,keys,means):
    maximum=0.
    for j in keys:
        program,forecast,*values=next(reader)
        check((site,names[j])==(program,forecast),'Historical point order changed')
        maximum=max(maximum,max(abs(float(x)-y) for x,y in zip(values,means[:,j],strict=True)))
    check(maximum<2.e-14,'Historical point mismatches')
    return maximum


def roster():
    earlier=release('support','frozen')
    labels=read(earlier('issued.json'))['methods']+list(METHODS)
    check(len(labels)==362 and labels[353]=='support','Changed rank field')
    return labels


def totals(sites,pin,lock):
    receipt=verify_issue('forecasts',sites,pin,lock)
    target=load_module(BANK/'read_targets.py',READER)
    labels=roster()
    names,spec=model.field(labels)
    historical=prior_indices(labels,names)
    banks=[release(s,'frozen') for s in RANKS]
    folder=ROOT/'losses'
    folder.mkdir()
    entries={}
    with checked(REPO/'results/repeat_five_support_points.csv',ORIGINAL).open() as f:
        rows=csv.reader(f)
        check(next(rows)==['site','forecast','all',*TARGETS],'Point header changed')
        for site,people in sites.items():
            pressure()
            path=folder/(site+'.npy')
            costs=np.lib.format.open_memmap(path,mode='w+',dtype=float,shape=(len(people),6,len(names)))
            for i,(key,value) in enumerate(people.items()):
                p,y=recover(target,site,key,value,banks,labels)
                loss=model.losses(p,y,spec)
                costs[i]=loss
                # Check directly at both ends of each pair block and the full nominee.
                for j in (0,353,361,362,len(names)-1,17731,100001):
                    a,b,w=spec[j]
                    expected=((w*p[int(a)]+(1-w)*p[int(b)]-y)**2).mean(0)
                    np.testing.assert_allclose(loss[:,j],expected,atol=2.e-14,rtol=0.)
            costs.flush()
            aggregate=costs.mean(0)
            del costs
            full=np.vstack((aggregate.mean(0),aggregate))
            gap=verify_points(rows,site,names,historical,full)
            points=folder/(site+'_points.npy')
            with points.open('xb') as out:
                np.save(out,full)
            entries[site]=dict(people=len(people),losses=digest(path),points=digest(points),gap=gap,
                               checked=len(historical),count=len(names))
            print('Checked',site,len(historical),gap,pressure(),flush=True)
        check(next(rows,None) is None,'Extra earlier points')
    return write(ROOT/'losses.json',dict(study=831,lock=lock,labels=labels,forecasts=pin,
                controls=receipt['checks'],sites=entries))


def assess(matrix,names,groups,compare,levels,endpoint):
    records={}
    for key in levels:
        ids=groups[key]
        j=names.index('expected_full')
        selected=np.ascontiguousarray(matrix[:,np.r_[ids,j]])
        subset=[names[k] for k in ids]+['expected_full']
        primary=compare(selected,subset,protocol=831)
        runs={'16384':primary}
        # Positive full points schedule the larger repeat, including both attribution checks.
        if (key=='full' and primary['gain']>0) or (key in {'support','expected_rotated'}
                and '65536' in records['full']):
            runs['65536']=compare(selected,subset,draws=65536,protocol=831)
        records[key]=runs
        if key in {'full','combined','support','expected_rotated'}:
            print(endpoint,key,primary['winner'],primary['percent'],primary['interval97_5'],pressure(),flush=True)
    return records


def score(sites,pin,lock):
    receipt=read(checked(ROOT/'losses.json',pin))
    labels=roster()
    check(receipt['study']==831 and receipt['lock']==lock and labels==receipt['labels'],
          'Incorrect score inventory')
    names,spec=model.field(labels)
    subsets=groups(labels,names,spec)
    prior=release('support','frozen')
    compare=load_module(prior('fast.py'),FAST).contrast
    results={}
    for site,people in sites.items():
        pressure()
        record=receipt['sites'][site]
        path=checked(ROOT/'losses'/(site+'.npy'),record['losses'])
        table=np.load(path,mmap_mode='r')
        check(table.shape==(len(people),6,len(names)),'Mismatched loss axis')
        entries={'all':assess(table.mean(1),names,subsets,compare,list(subsets),site)}
        for j,marker in enumerate(TARGETS):
            entries[marker]=assess(table[:,j,:],names,subsets,compare,['full','combined'],site+'/'+marker)
        del table
        results[site]=entries
        write(ROOT/(site+'_comparisons.json'),entries)
    decision=verdict({s:v['all'] for s,v in results.items()})
    report=dict(study=831,lock=lock,losses=pin,methods=labels,field=len(names),decision=decision,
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
