"""887. Compare additional isotope profiles with every assessed matched citrate forecast."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import systems_citrate_auxiliary as model
from scripts import systems_citrate_joint_test as old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN = '896f9db9cf2906c9569e0285cc98dfcbb7214510eb12831cbc070860b4ddc171'
PROTO = 'docs/repeat_systems_citrate_auxiliary_test_plan.md'
PREVIOUS = '578045c0968dd4d00a481d3996358cd74dc4c99cd5317a34506adfb81caf8d35'
CODE = ('scripts/systems_citrate_auxiliary_test.py','tests/test_systems_citrate_auxiliary_test.py',
        *old.CODE[:3],*model.CODE)
REFERENCES = ['redistribute/diagonal','joint878']


def extend(d,earlier,new,error):
    """Eligible control pairs, then nominee pairs, then the nominee on its own."""
    labels = earlier+new
    require(len(set(labels))==len(labels) and error.shape==(len(d),len(labels),6),
            'Duplicate or missing individual')
    start = len(earlier)
    last = len(labels)-1
    spec = []
    for j in range(start,len(labels)):
        if j<last:
            spec.append((j,j,1.))
        spec.extend((i,j,w) for i in range(j) for w in (.25,.5,.75))
    spec.append((last,last,1.))
    i,j,w = map(np.array,zip(*spec))
    names = [labels[a] if a==b else f'mix{int(100*t)}({labels[a]} | {labels[b]})' for a,b,t in spec]
    eligible = j<last
    groups = dict(eligible=np.flatnonzero(eligible),own=np.flatnonzero((j==last)&(i!=j)),
                  controls=np.flatnonzero(eligible&(i>=start)),
                  conventional=np.flatnonzero(eligible&(i>=last-3)))
    blocks = []
    for a in range(0,len(names),256):
        sl = slice(a,a+256)
        part = w[None,sl,None]*error[:,i[sl]]+(1-w[None,sl,None])*error[:,j[sl]]
        blocks.append(old.average(d,.5*np.abs(part).sum(2)))
    return names,np.column_stack(blocks),groups


def checked(path,pin):
    require(digest(path)==pin,'Unverified file '+str(path))
    return path


def record(path,pin):
    return json.loads(checked(path,pin).read_bytes())


def existing(folder,site,prior):
    """Retrieve original donor residuals and the full 879 loss extension."""
    replay = record(folder/'resampling.json',prior['prior'])
    meta = record(folder/'history.json',replay['history'])['sites'][site]
    archive = folder.parent/old.prior.OLDER/(site+'_points.csv.gz')
    with gzip.open(checked(archive,meta['table']),'rt') as f:
        names,point = zip(*[(r['method'],float(r['loss'])) for r in csv.DictReader(f)])
    with np.load(checked(folder/(site+'_prior.npz'),meta['file'])) as f:
        d,y,m,rows,roster,error,individuals,public = [f[k] for k in
            ('d','y','m','rows','roster','err','individuals','public')]
        np.testing.assert_allclose(f['loss'].mean(0),point,rtol=0.,atol=1.e-12)
    public = [names[i] for i in public]
    singles = [names[i] for i in individuals]
    best = names[np.argmin(point)]
    require(len(names)==meta['count'] and len(public)==18,'Wrong source count')
    with np.load(checked(folder/(site+'_min.npz'),replay['sites'][site]['file'])) as f:
        w,freq,prior_min = f['weights'],f['frequency'],f['values']
    check,counts = old.sampling.schedule(len(w[0]))
    np.testing.assert_equal(w,check)
    np.testing.assert_equal(freq,counts)
    require(abs(min(point)-prior_min[0])<1.e-12,'Previous field mismatch')
    scores = folder/'scores'
    with np.load(checked(scores/(site+'_new.npz'),prior['panels'][site]['file'])) as f:
        require(f['names'].tolist()[-9:]==old.issue.NAMES,'Wrong study 878 order')
        extra,loss = f['err'][:,-9:],f['loss']
    with gzip.open(checked(scores/'points.csv.gz',prior['points_sha256']),'rt') as f:
        entries = [r for r in csv.DictReader(f) if r['site']==site]
    cost = loss.mean(0)
    np.testing.assert_allclose(cost,[float(r['loss']) for r in entries],rtol=0.,atol=1.e-12)
    if cost.min()<prior_min[0]:
        best = entries[cost.argmin()]['method']
    minimum = np.minimum(prior_min,old.verified_minimum(loss,w))
    total = len(names)+len(entries)
    require(total==prior['panels'][site]['expanded']+1,'Incomplete previous field')
    return (d,y,m,rows,str(roster),np.concatenate([error,extra],1),singles+old.issue.NAMES,
            public,minimum,best,total,w,freq)

def assess(dest,site,latest,prior):
    folder = dest.parent/'2026-12-19-systems-citrate-joint-test'
    d,y,m,rows,roster,residual,singles,public,earlier,winner,total,w,freq = existing(folder,site,prior)
    n = len(np.unique(d))
    path = dest.parent/'2026-12-19-systems-citrate-auxiliary'/(site+'_pred.npz')
    with np.load(checked(path,latest['file'])) as f:
        np.testing.assert_array_equal(f['rows'],rows)
        require(str(f['roster'])==roster and f['names'].tolist()==model.NAMES,'Wrong new roster')
        pred = f['pred'].transpose(1,0,2)
    require(pred.shape==(len(d),len(model.NAMES),6) and pred.min()>=0 and
            np.max(abs(pred.sum(2)-m[:,None]))<1.e-12,'Invalid issued mass')
    error = np.concatenate([residual,pred-y[:,None]],axis=1)
    terms,added,groups = extend(d,singles,model.NAMES,error)
    require(len(set(terms))==len(terms) and len(groups['conventional'])==12,'Wrong groups')
    names = singles+model.NAMES
    people = old.average(d,.5*np.abs(error).sum(2))
    np.testing.assert_allclose(people[:,-1],added[:,-1],atol=1.e-12)
    points = [dict(site=site,method=key,loss=value,eligible=i<len(groups['eligible']))
              for i,(key,value) in enumerate(zip(terms,added.mean(0),strict=True))]
    records,omissions = [],[]
    def collect(endpoint,key,nominee,against,leader,count):
        scores,drops = old.contrast(site,endpoint,key,nominee,against,n,freq,leader,count)
        records.extend(scores)
        omissions.extend(drops)
    trial = w@added[:,-1]
    collect('TV','previous',trial,earlier,winner,total)
    new_min = old.verified_minimum(added[:,groups['eligible']],w)
    own_min = old.verified_minimum(added[:,groups['own']],w)
    minimum = np.minimum(earlier,new_min)
    for label,best,end in [('field',minimum,len(groups['eligible'])),
                           ('expanded',np.minimum(minimum,own_min),len(terms)-1)]:
        losses = added[:,:end].mean(0)
        leader = terms[losses.argmin()] if losses.min()<earlier[0] else winner
        require(abs(best[0]-min(losses.min(),earlier[0]))<1.e-12,'Winner discrepancy')
        collect('TV',label,trial,best,leader,total+end)
    for label,bank,labels in [('public',people[:,[names.index(k) for k in public]],public),
                              ('individuals',people[:,:-1],names[:-1]),
                              *[(k,added[:,groups[k]],[terms[i] for i in groups[k]])
                                for k in ('controls','conventional')]]:
        collect('TV',label,trial,old.verified_minimum(bank,w),labels[bank.mean(0).argmin()],len(labels))
    diagnostic = REFERENCES+model.NAMES
    errors = error[:,[names.index(k) for k in diagnostic]]
    for j,key in enumerate(['M1','M2','M3','M4','M5','M6','conditional','TV']):
        values = abs(errors[:,:,j]) if j<6 else .5*abs(errors).sum(2)
        if key=='conditional':
            values = values/m[:,None]
        sampled = w@old.average(d,values)
        for i,k in enumerate(diagnostic[:-1]):
            collect(key,k,sampled[:,-1],sampled[:,i],k,1)
    require(len(omissions)==n*87,'Incomplete donor deletion')
    file = dest/'scores'/(site+'_new.npz')
    with file.open('xb') as f:
        np.savez(f,loss=added,err=errors,names=diagnostic,eligible=len(groups['eligible']))
    return records,omissions,points,dict(file=digest(file),old=total,added=len(terms),
        field=total+len(groups['eligible']),expanded=total+len(terms)-1,donors=n,rows=len(d))


def run(dest,pin):
    torch.set_num_threads(1)
    code = {k:digest(REPO/k) for k in CODE}
    lock = {line[66:]:line[:64] for line in (dest/'program.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**code,PROTO:PLAN} and digest(REPO/PROTO)==PLAN,'Unexpected program')
    latest = record(dest.parent/'2026-12-19-systems-citrate-auxiliary/issued.json',pin)
    require(latest['study']==886 and latest['plan']==model.PLAN and latest['methods']==model.NAMES and
            latest['code']=={k:code[k] for k in model.CODE},'Wrong issuance')
    prior = record(dest.parent/'2026-12-19-systems-citrate-joint-test/scores/assessment.json',PREVIOUS)
    require(prior['study']==879 and prior['code']=={k:code[k] for k in old.CODE},'Changed 879')
    folder = dest/'scores'
    folder.mkdir()
    panels,summary,omitted,points = {},[],[],[]
    for site in SITES:
        a,b,c,entry = assess(dest,site,latest['sites'][site],prior)
        panels[site] = entry
        summary.extend(a)
        omitted.extend(b)
        points.extend(c)
        print(site,entry,flush=True)
    require(code=={k:digest(REPO/k) for k in CODE},'Assessment changed')
    keys = ['field','expanded','previous','individuals','controls','conventional','public',*model.NAMES[:2]]
    decisions = {k:old.decision(summary,[k]) for k in keys}
    decisions['contribution'] = old.decision(summary,[REFERENCES[0],model.NAMES[3]])
    output = dict(study=887,plan=PLAN,code=code,predictions=pin,prior=PREVIOUS,panels=panels,
                  decisions=decisions,comparisons=len(summary),omissions=len(omitted),points=len(points))
    for label,rows in [('summary',summary),('omissions',omitted),('points',points)]:
        output[label+'_sha256'] = old.archive_csv(folder/(label+'.csv.gz'),rows)
    receipt = folder/'assessment.json'
    with receipt.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
    print('Saved',digest(receipt),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
