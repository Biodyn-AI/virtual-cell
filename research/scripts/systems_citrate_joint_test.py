"""Study 879. Conditional isotope reconstruction against every archived challenger."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import systems_citrate_joint as issue
from scripts import systems_citrate_joint_parent as prior
from scripts import systems_citrate_joint_resampling as sampling
from scripts.systems_citrate_joint_parent import digest, require, REPO

NOMINEE = issue.NAMES[-1]
BASE = 'redistribute/diagonal'
PREVIOUS = 'common579'
CODE = ('scripts/systems_citrate_joint_test.py','tests/test_systems_citrate_joint_test.py','scripts/systems_citrate_joint_resampling.py',*issue.CODE)


def average(d,values):
    return np.stack([values[d==i].mean(0) for i in np.unique(d)])


def expansion(err,names,d):
    """Mix before taking absolute values. Old profiles remain available in the prior field."""
    start = len(names)-len(issue.NAMES)
    require(names[start:]==issue.NAMES and len(names)==err.shape[1],'Incorrect individuals')
    spec = []
    controls = []
    for j in range(start,len(names)):
        if j==len(names)-1:
            stop = len(spec)
        if j<len(names)-1:
            controls.append(len(spec))
            spec.append((j,j,1.))
        for i in range(j):
            for w in (.25,.5,.75):
                if i>=start and j<len(names)-1:
                    controls.append(len(spec))
                spec.append((i,j,w))
    spec.append((j,j,1.))
    terms = [names[i] if i==j else f'mix{int(100*w)}({names[i]} | {names[j]})' for i,j,w in spec]
    losses = []
    for offset in range(0,len(spec),256):
        block = spec[offset:offset+256]
        mix = np.stack([w*err[:,i]+(1.-w)*err[:,j] for i,j,w in block],axis=1)
        loss = average(d,.5*abs(mix).sum(2))
        # Replay against TV as the sum of positive errors for mass-conserving fits.
        if np.max(abs(mix.sum(2)))<1.e-10:
            np.testing.assert_allclose(average(d,np.maximum(0.,mix).sum(2)),loss,atol=1.e-10,rtol=0.)
        losses.append(loss)
    return terms,np.column_stack(losses),np.array(controls),stop


def intervals(gain,freq,denom=None):
    levels = ['95','975','99375']
    q = np.array([.025,.975,.0125,.9875,.003125,.996875])
    if denom is not None and (denom==0).any():
        bounds = [None]*6
    else:
        z = gain if denom is None else 100.*gain/denom
        if freq is None:
            bounds = np.quantile(z,q)
        else:
            order = np.argsort(z)
            bounds = z[order[np.searchsorted(freq[order].cumsum(),q*freq.sum())]]
    return {side+k:b for (side,k),b in zip([(s,k) for k in levels for s in ('lower','upper')],bounds,strict=True)}


def decision(rows,keys):
    relevant = [r for r in rows if r['endpoint']=='TV' and r['margin']==0
                and r['comparison'] in keys and r['method']=='sample']
    flags = []
    adverse = []
    for site in prior.SITES:
        items = [r for r in relevant if r['site']==site]
        require(len(items)==2*len(keys) and {(r['draws'],r['comparison']) for r in items}
                =={(n,k) for k in keys for n in sampling.DRAWS},'Missing comparisons')
        if all(min(r['gain'],r['lower975'],r['min_omit'])>0 for r in items):
            flags.append(site)
        if any(r['upper975']<0 for r in items):
            adverse.append(site)
    return dict(keys=keys,favorable=flags,adverse=adverse,
                passes='Michigan' in flags and len(flags)>1 and not adverse)


def contrast(site,endpoint,key,trial,rival,n,freq,winner,count):
    """Score omissions at the original fixed margin and nested draw prefixes."""
    checks = []
    schedules = [('sample',slice(n+1,n+1+s),None) for s in sampling.DRAWS]
    if len(freq) and key in ('field','expanded'):
        schedules.append(('exact',slice(-len(freq),None),freq))
    for mode,sl,probs in schedules:
        for margin in (0.,.02,.05):
            gain = (1.-margin)*rival-trial
            bounds = intervals(gain[sl],probs)
            relative = intervals(gain[sl],probs,rival[sl])
            checks.append(dict(site=site,endpoint=endpoint,comparison=key,method=mode,
                               draws=len(gain[sl]),margin=margin,donors=n,winner=winner,competitors=count,
                               loss=trial[0],rival_loss=rival[0],gain=gain[0],
                               gain_pct=100.*gain[0]/rival[0] if rival[0]>0 else None,
                               zero_draws=int((rival[sl]==0).sum()),min_omit=gain[1:n+1].min(),
                               **bounds,**{k+'_pct':v for k,v in relative.items()}))
    omissions = [dict(site=site,endpoint=endpoint,comparison=key,omitted=i,
                      loss=trial[i+1],best=rival[i+1],gain=rival[i+1]-trial[i+1],
                      gain02=.98*rival[i+1]-trial[i+1],gain05=.95*rival[i+1]-trial[i+1]) for i in range(n)]
    return checks,omissions


def earlier_names(path,pin):
    require(digest(path)==pin,'Changed 579 table')
    with gzip.open(path,'rt') as f:
        return [r['method'] for r in csv.DictReader(f)]


def verified_minimum(loss,weights):
    if loss.shape[1]==1:
        return weights@loss[:,0]
    best = sampling.best(loss,weights)
    other = sampling.best(loss,weights,True)
    np.testing.assert_allclose(best,other,rtol=0.,atol=1.e-12)
    return best


def archive_csv(path,rows):
    with path.open('xb') as f:
        import io
        with gzip.GzipFile(mode='wb',fileobj=f,mtime=0) as zipped,io.TextIOWrapper(zipped) as out:
            writer = csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    return digest(path)


def assess(root,site,latest,meta,minimum):
    packet = root/(site+'_prior.npz')
    require(digest(packet)==meta['file'],'Unknown historical predictions')
    with np.load(packet) as previous:
        d,y,m,rows,roster,loss,individual,public,err = [previous[k] for k in
            ('d','y','m','rows','roster','loss','individuals','public','err')]
        inputs = previous['ingredients'][:6]
    names = earlier_names(root.parent/prior.OLDER/(site+'_points.csv.gz'),meta['table'])
    require(len(names)==loss.shape[1]==prior.COUNTS[site] and np.array_equal(rows,np.sort(rows)),
            'Missing historical forecast')
    folder = root.parent/'2026-12-19-systems-citrate-joint'
    path = folder/(site+'_pred.npz')
    require(digest(path)==latest['file'] and str(roster)==latest['roster'],'Unknown predictions')
    with np.load(path) as f:
        np.testing.assert_equal(f['rows'],rows)
        np.testing.assert_equal(f['names'],issue.NAMES)
        np.testing.assert_equal(f['roster'],roster)
        fresh = f['pred'].transpose(1,0,2)
    require(fresh.shape==(len(y),len(issue.NAMES),6) and fresh.min()>=0 and
            np.max(abs(fresh.sum(2)-m[:,None]))<1.e-12,'Invalid composition')
    path = root/(site+'_min.npz')
    require(digest(path)==minimum['file'],'Changed previous selection')
    with np.load(path) as f:
        history,w,freq = f['values'],f['weights'],f['frequency']
    n = len(loss)
    verify,counts = sampling.schedule(n)
    np.testing.assert_equal(w,verify)
    np.testing.assert_equal(freq,counts)
    earlier = loss.mean(0)
    require(abs(earlier.min()-history[0])<1.e-12,'Earlier winner mismatch')
    singles = [names[i] for i in individual]+issue.NAMES
    error = np.concatenate((err,fresh-y[:,None]),axis=1)
    terms,added,controls,stop = expansion(error,singles,d)
    require(len(set(names+terms))==len(names)+len(terms),'Overlapping forecast names')
    people = average(d,.5*abs(error).sum(2))
    np.testing.assert_allclose(people[:,:len(individual)],loss[:,individual],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(people[:,-1],added[:,-1],atol=1.e-12,rtol=0.)
    # All previous individual and pair losses are already registered. Store the new rows separately.
    emitted = [dict(site=site,method=name,loss=value,eligible=i<stop) for i,(name,value)
               in enumerate(zip(terms,added.mean(0),strict=True))]
    records,omissions = [],[]
    def collect(endpoint,key,trial,rival,winner,count):
        comparisons,omitted = contrast(site,endpoint,key,trial,rival,n,freq,winner,count)
        records.extend(comparisons)
        omissions.extend(omitted)
    trial = w@added[:,-1]
    rival = names[earlier.argmin()]
    collect('TV','previous',trial,history,rival,len(names))
    # The current controls form a separate pool, merging with the old field only after reselection.
    eligible = verified_minimum(added[:,:stop],w)
    own = verified_minimum(added[:,stop:-1],w)
    for key,best,end in [('field',np.minimum(history,eligible),stop),
                         ('expanded',np.minimum(np.minimum(history,eligible),own),added.shape[1]-1)]:
        points = np.r_[earlier,added[:,:end].mean(0)]
        require(abs(best[0]-points.min())<1.e-12,'Group winner mismatch')
        collect('TV',key,trial,best,(names+terms)[points.argmin()],len(points))
    for key,bank,labels in [('public',loss[:,public],[names[i] for i in public]),
                            ('individuals',people[:,:-1],singles[:-1]),
                            ('controls',added[:,controls],[terms[i] for i in controls])]:
        collect('TV',key,trial,verified_minimum(bank,w),labels[bank.mean(0).argmin()],len(labels))
    diagnostic = [BASE,PREVIOUS,*issue.NAMES[:-1]]
    keys = diagnostic+[names[i] for i in inputs]
    require(len(set(keys))==len(keys),'Repeated component')
    for key in keys:
        col = singles.index(key)
        collect('TV',key,trial,w@people[:,col],key,1)
    focus = [singles.index(k) for k in diagnostic]+[len(singles)-1]
    for j in range(7):
        endpoint = 'M'+str(j+1) if j<6 else 'conditional'
        values = abs(error[:,focus,j]) if j<6 else .5*abs(error[:,focus]).sum(2)/m[:,None]
        sampled = w@average(d,values)
        for i,key in enumerate(diagnostic):
            collect(endpoint,key,sampled[:,-1],sampled[:,i],key,1)
    require(len(omissions)==n*(6+len(keys)+7*len(diagnostic)),'Missing donor deletion')
    datafile = root/'scores'/(site+'_new.npz')
    with datafile.open('xb') as f:
        np.savez(f,loss=added,err=error[:,focus],names=[*diagnostic,NOMINEE],eligible=stop)
    return records,omissions,emitted,dict(file=digest(datafile),old=len(names),added=len(terms),
                field=len(names)+stop,expanded=len(names)+len(terms)-1,donors=n,rows=len(rows))


def score(root,pin,check):
    torch.set_num_threads(1)
    code = {k:digest(REPO/k) for k in CODE}
    path = root.parent/'2026-12-19-systems-citrate-joint/issued.json'
    require(digest(path)==pin and digest(REPO/sampling.PROTO)==sampling.PLAN,'Wrong registration')
    latest = json.loads(path.read_bytes())
    require(latest['code']==issue.stamp() and latest['parent']==prior.RELEASE and
            latest['study']==878 and latest['plan']==issue.PLAN,'Unregistered model')
    require(digest(root/'resampling.json')==check,'Wrong resampling')
    minima = json.loads((root/'resampling.json').read_bytes())
    require(minima['plan']==sampling.PLAN and minima['code']==digest(Path(sampling.__file__)) and
            minima['history']==digest(root/'history.json'),'Changed prior')
    history = json.loads((root/'history.json').read_bytes())
    require(history['parent']==prior.RELEASE and history['code']==digest(Path(prior.__file__)),'Wrong source')
    dest = root/'scores'
    dest.mkdir()
    panels,summary,omitted,points = {},[],[],[]
    for site in prior.SITES:
        a,b,c,entry = assess(root,site,latest['sites'][site],history['sites'][site],minima['sites'][site])
        panels[site] = entry
        summary.extend(a)
        omitted.extend(b)
        points.extend(c)
        print(site,entry,flush=True)
    require(code=={k:digest(REPO/k) for k in CODE},'Assessment changed')
    decisions = {key:decision(summary,[key]) for key in ('field','expanded','public','previous','individuals')}
    decisions['contribution'] = decision(summary,[issue.NAMES[i] for i in (0,1,2,5)])
    output = dict(study=879,plan=sampling.PLAN,code=code,predictions=pin,prior=check,panels=panels,
                  decisions=decisions,comparisons=len(summary),omissions=len(omitted),points=len(points))
    for name,rows in [('summary',summary),('omissions',omitted),('points',points)]:
        output[name+'_sha256'] = archive_csv(dest/(name+'.csv.gz'),rows)
    receipt = dest/'assessment.json'
    with receipt.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
    print('Saved',digest(receipt),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
