"""882. Post hoc screen of common forecasts. All uncertainty conditions on both choices."""
from pathlib import Path
import csv
import gzip
import io
import json
import sys

import numpy as np

from scripts import systems_division_renewal_score as division
from scripts import systems_growth_transport_test as growth
from scripts import systems_protein_adaptive_run as protein

BASE = division.m.BASE
OUT = BASE/'2026-12-19-systems-shared-winners'
CITRATE = BASE/'2026-12-19-systems-citrate-joint-test'
PLAN = '87fbe058544a65a05cb40c39433d82085b1cfc657c56465789c3288dd2f2e1ca'
PINS = {
    'protein':'fc455ac58f949c28787a627866f177b2bcfd29a1bfdcf212342fe5486ee5cdf0',
    'division':'41cd4157115fe76c1b6f0a2b4f40d09d624c81273079c850b610f7f5185d8f76',
    'history':'2760989673060b4d5921ea635e4a5d87d5269cc26a1245b5b21e0ae701f2876f',
    'citrate':'578045c0968dd4d00a481d3996358cd74dc4c99cd5317a34506adfb81caf8d35',
}
digest = growth.net.digest


def checked(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Changed source {path}')
    return path


def screen(entries,incumbent):
    names = sorted(set.intersection(*(set(v) for v in entries.values())))
    if not names:
        raise ValueError('No common forecasts')
    old = np.array([incumbent[k] for k in entries])
    estimates = np.array([[entry[key] for key in names] for entry in entries.values()])
    assert np.isfinite(estimates).all() and (old>0).all()
    gain = 100*(1-estimates/old[:,None])
    lowest = gain.min(axis=0)
    return names,gain,names[lowest.argmax()],int((lowest>1.e-7).sum())


def growth_weights(rows,loss):
    return growth.old.omissions(rows,'date')[1]@loss


def paired(kind,loss,rows=None):
    if kind=='growth':
        full = growth_weights(rows,loss)
        sample = np.vstack([w@loss for w in growth.old.draws(rows,'date',32768)])
    else:
        n = len(loss)
        full = np.vstack([loss.mean(0),(loss.sum(0)-loss)/(n-1)])
        if kind=='division':
            weights,mass = division.draws(n)
            sample = np.repeat(weights@loss,mass,axis=0)
        else:
            rng = np.random.default_rng(882)
            sample = rng.multinomial(n,[1/n]*n,32768)@loss/n
    def relative(v):
        return 100*(1-v[:,1:]/v[:,[0]])
    valid = sample[:,0]>0
    assert (full[:,0]>0).all()
    return dict(loss=full[0,1:].tolist(),rival_loss=full[0,0],draws=len(sample),
                empty_attempts=32768-len(sample) if kind=='growth' else 0,
                omitted_pct=relative(full[1:]).tolist(),
                undefined=int((~valid).sum()),omissions=len(full)-1,
                gain_pct=relative(full)[0].tolist(),worst_omit_pct=relative(full[1:]).min(0).tolist(),
                limits975_pct=np.quantile(relative(sample[valid]),[.0125,.9875],axis=0).T.tolist())


def series(names,loss,prior):
    old = np.asarray(prior)
    assert len(set(names))==len(names)==loss.shape[1] and np.isfinite(loss).all()
    point = loss.mean(0)
    best = old[point[old].argmin()]
    keep = np.ones(len(names),bool)
    keep[old] = False
    return names[best],loss[:,best],dict(zip(np.array(names)[keep].tolist(),loss[:,keep].T,strict=True))


def protein_panels():
    root = protein.ROOT/'scores'
    with gzip.open(checked(root/'comparisons.json.gz',PINS['protein'])) as f:
        meta = json.load(f)
    names,_,fields = protein.fields(meta['methods'])
    assert len(fields['previous'])==71177
    return {s:series(names,np.load(checked(root/(s+'.npy'),pin)),fields['previous'])
            for s,pin in meta['participant'].items()}


def division_panels():
    root = division.ROOT
    ledger = checked(root.parent/'SHA256SUMS',PINS['division'])
    pins = {k:v for v,k in [line.split('  ',1) for line in ledger.read_text().splitlines()]}
    panels = {}
    for site in ('Clemson20','Granada'):
        path = root/(site+'_all.npz')
        with np.load(checked(path,pins['assessment/'+path.name])) as z:
            names = z['labels'].tolist()
            labels,groups = division.labels_and_groups(names[:208])
            assert names==labels
            panels[site] = series(names+['renewal'],np.column_stack([z['loss'],z['candidate']]),groups['prior'])
    return panels


def citrate_panels():
    root = CITRATE/'scores'
    meta = json.loads(checked(root/'assessment.json',PINS['citrate']).read_text())
    history = json.loads(checked(CITRATE/'history.json',PINS['history']).read_text())
    tables = {k:[] for k in meta['panels']}
    with gzip.open(checked(root/'points.csv.gz',meta['points_sha256']),'rt') as f:
        for r in csv.DictReader(f):
            tables[r['site']].append((r['method'],float(r['loss'])))
    panels = {}
    for site,items in tables.items():
        old = history['sites'][site]
        table = BASE/'2026-12-18-citrate-common'/(site+'_points.csv.gz')
        with gzip.open(checked(table,old['table']),'rt') as f:
            i,row = min(enumerate(csv.DictReader(f)),key=lambda t:float(t[1]['loss']))
        with np.load(checked(CITRATE/(site+'_prior.npz'),old['file'])) as z:
            winner = z['loss'][:,i].copy()
        np.testing.assert_allclose(winner.mean(),float(row['loss']),rtol=1.e-12)
        with np.load(checked(root/(site+'_new.npz'),meta['panels'][site]['file'])) as z:
            loss = z['loss']
        labels,point = zip(*items)
        np.testing.assert_allclose(loss.mean(0),point,rtol=1.e-12)
        assert len(set(labels))==len(items)==meta['panels'][site]['added']
        panels[site] = row['method'],winner,dict(zip(labels,loss.T,strict=True))
    return panels


def growth_panels(pin):
    root = growth.OUT/'scores'
    info = json.loads(checked(root/'summary.json',pin).read_text())
    banks = growth.load(info['issued'])
    reader = growth.net.release('nci_unmeasured_scored',growth.old.SCORED,manifest='release.sha256')
    runs = {'all245':{},'historical':{}}
    for site,(rows,labels,p) in banks.items():
        name = site+'_date.npz'
        names,ix = growth.old.mix(labels)
        with np.load(checked(root/name,info['files'][name])) as z:
            assert names==z['names'].tolist()
            point = z['mae']
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            y = z['values']
        for field in runs:
            old = growth.fields(ix)[field]
            pick = old[point[old].argmin()]
            fresh = np.setdiff1d(np.arange(len(ix)),old)
            pred = {names[i]:point[i] for i in fresh}
            runs[field][site] = names[pick],point[pick],pred,(rows,p,y,dict(zip(names,ix,strict=True)))
    return runs


def examine(kind,panels,nominee,writer):
    entries,incumbent = {},{}
    for site,(_,leader,values,*_) in panels.items():
        entries[site] = {k:v.mean() for k,v in values.items()}
        incumbent[site] = leader.mean()
    keys,gain,pick,n = screen(entries,incumbent)
    for name,row in zip(keys,gain.T,strict=True):
        writer.writerow([kind,name,*row,*(['']*(6-len(row)))])
    sites = {}
    for site,(winner,leader,values,*extra) in panels.items():
        local = min(entries[site],key=lambda k:(entries[site][k],k))
        roles = dict(common=pick,local=local,nominee=nominee)
        if extra:
            roles['uniform'] = 'uniform_blend880'
            rows,p,y,index = extra[0]
            ids = np.stack([index[k] for k in [winner,*roles.values()]])
            loss = abs(.5*(p[:,ids[:,0]]+p[:,ids[:,1]])-y[:,None])
            stats = paired('growth',loss,rows)
        else:
            loss = np.column_stack([leader]+[values[k] for k in roles.values()])
            stats = paired(kind,loss)
        np.testing.assert_allclose([stats['rival_loss'],*stats['loss']],
                                   [incumbent[site],*[entries[site][k] for k in roles.values()]],
                                   atol=1.e-12,rtol=1.e-12)
        sites[site] = dict(winner=winner,issued=len(entries[site]),roles=roles,**stats)
    local_gains = [v['gain_pct'][1] for v in sites.values()]
    report = dict(sites=sites,common=len(keys),improved=n,selected=pick,
                  worst_gain=gain.min(0).max(),switched=min(local_gains),
                  switched_sites=sum(x>1.e-7 for x in local_gains))
    print(kind,len(keys),n,pick,report['worst_gain'],report['switched'],flush=True)
    return report


def run(pin):
    assert __debug__ and digest(Path('docs/repeat_systems_shared_winners_plan.md'))==PLAN
    reports = {}
    path = OUT/'gains.csv.gz'
    with path.open('xb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream,lineterminator='\n')
            writer.writerow(['task','method',*[f'site_{i}_pct' for i in range(1,7)]])
            reports['protein'] = examine('protein',protein_panels(),'adaptive_joint',writer)
            reports['division'] = examine('division',division_panels(),'renewal',writer)
            reports['citrate'] = examine('citrate',citrate_panels(),'joint878',writer)
            for name,panels in growth_panels(pin).items():
                reports[name] = examine(name,panels,'transport',writer)
    out = OUT/'screen.json'
    with out.open('x') as f:
        json.dump(dict(plan=PLAN,code=digest(Path(__file__)),parents=dict(PINS,growth=pin),
                       points=digest(path),reports=reports),f,indent=2,allow_nan=False)
    print(digest(out))


if __name__=='__main__':
    run(sys.argv[1])
