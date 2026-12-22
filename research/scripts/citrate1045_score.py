"""1045. Score paired inverse projections on the complete historical field."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import citrate1045 as model
from scripts.systems_citrate_innovations_score import oracle
from scripts import citrate1038_score as prior_test
from scripts.systems_citrate_bridge_score import diagnostic as movement_diagnostic
from scripts.systems_citrate_tangent_test import replay
from scripts.systems_citrate_auxiliary_test import checked,record,extend,old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN,PROTO,CODE = model.PLAN,model.PROTO,model.CODE
PREVIOUS = 'e1d6689c25191c0f5239b818cc22234f0fcfa2e9de69e99ff3cded46e63c22f5'
REFERENCES = [*prior_test.REFERENCES,'flow1038','flow1038/magnitude']


def history(dest,site,prior):
    # 1038 independently checked every earlier single and every draw's minimum.
    parent = dest.parent/'2026-12-21-citrate-1038'
    folder = parent/'scores'
    ledger = record(parent/'review.json','75bb193936f7d0da5bbaafcfb269418489396f9feebaeb0aa044339216173550')
    require(ledger['assessment']==PREVIOUS,'Wrong historical review')
    with np.load(checked(parent/(site+'_old.npz'),prior['panels'][site]['history'])) as f:
        d,y,m,rows,error = [f[k] for k in ['d','y','m','rows','residual']]
        roster,singles,best,total = str(f['roster']),f['singles'].tolist(),str(f['winner']),int(f['total'])
        w,freq = old.sampling.schedule(len(np.unique(d)))
        minimum = np.load(checked(parent/(site+'_previous.npy'),ledger['sites'][site]['previous_file']))
        np.testing.assert_allclose(minimum,f['earlier'],rtol=0.,atol=1.e-12)
    with gzip.open(checked(folder/'points.csv.gz',prior['points_sha256']),'rt') as f:
        points = [(r['method'],float(r['loss'])) for r in csv.DictReader(f) if r['site']==site]
    panel = prior['panels'][site]
    extra = prior_test.model.NAMES
    with np.load(checked(folder/(site+'_new.npz'),panel['file'])) as f:
        require(f['names'].tolist()[-len(extra):]==extra,'Wrong 1038 entries')
        error = np.concatenate([error,f['err'][:,-len(extra):]],1)
        loss = replay(d,error,singles,extra,points)
        np.testing.assert_allclose(loss,f['loss'],rtol=0.,atol=1.e-12)
    name,value = min(points,key=lambda x:x[1])
    if value<minimum[0]:
        best = name
    minimum = np.minimum(minimum,old.verified_minimum(loss,w))
    total += len(points)
    require(total==panel['expanded']+1,'Incomplete prior competition')
    return d,y,m,rows,roster,error,singles+extra,minimum,best,total,w,freq


def assess(dest,site,latest,prior):
    d,y,m,rows,roster,residual,singles,earlier,winner,total,w,freq = history(dest,site,prior)
    n = len(np.unique(d))
    # Retain exactly the bank used for mixing to allow separate replay of all additions.
    cache = dest/(site+'_old.npz')
    with cache.open('xb') as f:
        np.savez(f,d=d,y=y,m=m,rows=rows,roster=roster,residual=residual,singles=singles,
                 earlier=earlier,winner=winner,total=total)
    path = dest/(site+'_pred.npz')
    with np.load(checked(path,latest['file'])) as f:
        np.testing.assert_array_equal(f['rows'],rows)
        require(str(f['roster'])==roster and f['names'].tolist()==model.NAMES,'Wrong new roster')
        pred = f['pred'].transpose(1,0,2)
        changes = f['changes']
    require(pred.shape==(len(d),len(model.NAMES),6) and pred.min()>=0 and
            np.max(abs(pred.sum(2)-m[:,None]))<1.e-12,'Invalid issued mass')
    error = np.concatenate([residual,pred-y[:,None]],axis=1)
    terms,added,groups = extend(d,singles,model.NAMES,error)
    require(len(set(terms))==len(terms) and len(groups['controls'])==70,'Wrong groups')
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
        if label=='field':
            field_leader = leader
    controls = groups['controls']
    for label,bank,labels in [('individuals',people[:,:-1],names[:-1]),
                              ('controls',added[:,controls],[terms[i] for i in controls])]:
        collect('TV',label,trial,old.verified_minimum(bank,w),labels[bank.mean(0).argmin()],len(labels))
    reference_names = REFERENCES+model.NAMES
    errors = error[:,[names.index(k) for k in reference_names]]
    for key in reference_names[:-1]:
        collect('TV',key,trial,w@people[:,names.index(key)],key,1)
    # Include the 1004 Michigan winner on each unchanged series.
    mixture = 'mix25(proxy/adapt/condensation/0.5/0/0 | disagreement1004/rotated)'
    probe = error[:,names.index('proxy/adapt/condensation/0.5/0/0')]
    mixed = .25*probe+.75*errors[:,REFERENCES.index('disagreement1004/rotated')]
    collect('TV','Michigan1004',trial,w@old.average(d,.5*abs(mixed).sum(1)),mixture,1)
    require(len(omissions)==n*48,'Incomplete donor deletion')
    # Keep the three answer-dependent limits outside the competition and decisions.
    limits = {}
    for key,loss in oracle(d,error[:,-len(model.NAMES):],errors[:,0]).items():
        checks,deletions = old.contrast(site,'bound' if key=='field' else key,'field',
                                        w@loss,minimum,n,freq,field_leader,total+len(groups['eligible']))
        limits[key] = dict(intervals=checks,omissions=deletions)
    file = dest/'scores'/(site+'_new.npz')
    with file.open('xb') as f:
        np.savez(f,loss=added,err=errors,names=reference_names,eligible=len(groups['eligible']))
    shifts = movement_diagnostic(d,error[:,-len(model.NAMES):],errors[:,REFERENCES.index('redistribute/diagonal')],w,freq,changes)
    return records,omissions,points,limits,shifts,dict(file=digest(file),history=digest(cache),old=total,added=len(terms),
        field=total+len(groups['eligible']),expanded=total+len(terms)-1,donors=n,rows=len(d))


def run(dest,pin):
    torch.set_num_threads(1)
    code = {k:digest(REPO/k) for k in CODE}
    lock = {line[66:]:line[:64] for line in (dest/'program.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**code,PROTO:PLAN} and digest(REPO/PROTO)==PLAN,'Unexpected program')
    latest = record(dest/'issued.json',pin)
    require(latest['study']==1045 and latest['plan']==model.PLAN and latest['methods']==model.NAMES and
            latest['code']=={k:code[k] for k in model.CODE},'Wrong issuance')
    source = dest.parent/'2026-12-21-citrate-1038'
    prior = record(source/'scores/assessment.json',PREVIOUS)
    require(prior['study']==1038 and prior['code']=={k:code[k] for k in prior_test.CODE},'Changed 1038')
    folder = dest/'scores'
    folder.mkdir()
    panels,summary,omitted,points,ceilings = {},[],[],[],{}
    changes = {}
    for site in SITES:
        a,b,c,ceilings[site],changes[site],entry = assess(dest,site,latest['sites'][site],prior)
        panels[site] = entry
        summary.extend(a)
        omitted.extend(b)
        points.extend(c)
        print(site,entry,flush=True)
    require(code=={k:digest(REPO/k) for k in CODE},'Assessment changed')
    keys = ['field','expanded','previous','individuals','controls']
    decisions = {k:old.decision(summary,[k]) for k in keys}
    decisions['contribution'] = old.decision(summary,model.NAMES[:4])
    output = dict(study=1045,plan=PLAN,code=code,predictions=pin,prior=PREVIOUS,panels=panels,
                  decisions=decisions,comparisons=len(summary),omissions=len(omitted),points=len(points))
    for label,rows in [('summary',summary),('omissions',omitted),('points',points)]:
        output[label+'_sha256'] = old.archive_csv(folder/(label+'.csv.gz'),rows)
    diagnostic = folder/'bound.json'
    with diagnostic.open('x') as out:
        json.dump(dict(scope='Optimistic capacities with true outcomes, never forecasts',
                       issued=pin,sites=ceilings),out,indent=2,allow_nan=False)
    output['bound_sha256'] = digest(diagnostic)
    moves = folder/'movement.json'
    with moves.open('x') as out:
        json.dump(dict(issued=pin,sites=changes),out,indent=2,allow_nan=False)
    output['movement_sha256'] = digest(moves)
    receipt = folder/'assessment.json'
    with receipt.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
    print('Saved',digest(receipt),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
