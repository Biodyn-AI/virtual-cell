"""1011. Test companion-error corrections against all citrate estimates."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import systems_citrate_innovations as model
from scripts.systems_citrate_channels_score import bound
from scripts import systems_citrate_thresholds_score as prior_test
from scripts.systems_citrate_disagreement_support import movement
from scripts.systems_citrate_tangent_test import replay
from scripts.systems_citrate_auxiliary_test import checked,record,extend,old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN,PROTO,CODE = model.PLAN,model.PROTO,model.CODE
PREVIOUS = '439ac4504ac49aff96c4b1ea4154eb9fb964c822603d8a495c50abfb1086fdb6'
REFERENCES = [*prior_test.REFERENCES,'thresholds1009','thresholds1009/no_deletions']


def history(dest,site,prior):
    earlier = dest.parent/'2026-12-19-systems-citrate-disagreement'/'scores'
    previous = record(earlier/'assessment.json',prior['prior'])
    d,y,m,rows,roster,error,singles,minimum,best,total,w,freq = prior_test.history(dest,site,previous)
    folder = dest.parent/'2026-12-19-systems-citrate-thresholds'/'scores'
    with gzip.open(checked(folder/'points.csv.gz',prior['points_sha256']),'rt') as f:
        points = [(r['method'],float(r['loss'])) for r in csv.DictReader(f) if r['site']==site]
    panel = prior['panels'][site]
    extra = prior_test.model.NAMES
    with np.load(checked(folder/(site+'_new.npz'),panel['file'])) as f:
        require(f['names'].tolist()[-len(extra):]==extra,'Wrong 1009 entries')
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


def oracle(d,errors,baseline):
    # The limits have access to the true outcomes. Never include these in any field.
    losses = .5*abs(errors).sum(2)
    return dict(field=old.average(d,bound(baseline,errors[:,-1])),
                person=old.average(d,losses).min(1),tumor=old.average(d,losses.min(1)))


def diagnostic(d,errors,baseline,W,freq,changes):
    n = len(np.unique(d))
    def summarize(values):
        z = W@old.average(d,values)
        intervals = {str(k):old.intervals(z[n+1:n+1+k],None) for k in (16384,65536)}
        if len(freq):
            intervals['exact'] = old.intervals(z[-len(freq):],freq)
        return dict(point=z[0],omissions=z[1:n+1].tolist(),intervals=intervals)
    output = {}
    for mode,j in [('full',-1),('unrestricted',0)]:
        measured = movement(baseline,errors[:,j])
        output[mode] = {k:summarize(z) for k,z in measured.items()}
        active = np.max(abs(changes[j]),axis=1)>1.e-12
        output[mode]['moved_people'] = int(np.unique(d[active]).size)
    return output


def assess(dest,site,latest,prior):
    d,y,m,rows,roster,residual,singles,earlier,winner,total,w,freq = history(dest,site,prior)
    n = len(np.unique(d))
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
    require(len(omissions)==n*36,'Incomplete donor deletion')
    # Keep the three answer-dependent limits outside the competition and decisions.
    limits = {}
    for key,loss in oracle(d,error[:,-len(model.NAMES):],errors[:,0]).items():
        checks,deletions = old.contrast(site,'bound' if key=='field' else key,'field',
                                        w@loss,minimum,n,freq,field_leader,total+len(groups['eligible']))
        limits[key] = dict(intervals=checks,omissions=deletions)
    file = dest/'scores'/(site+'_new.npz')
    with file.open('xb') as f:
        np.savez(f,loss=added,err=errors,names=reference_names,eligible=len(groups['eligible']))
    shifts = diagnostic(d,error[:,-len(model.NAMES):],errors[:,REFERENCES.index('thresholds1009')],w,freq,changes)
    return records,omissions,points,limits,shifts,dict(file=digest(file),old=total,added=len(terms),
        field=total+len(groups['eligible']),expanded=total+len(terms)-1,donors=n,rows=len(d))


def run(dest,pin):
    torch.set_num_threads(1)
    code = {k:digest(REPO/k) for k in CODE}
    lock = {line[66:]:line[:64] for line in (dest/'program.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**code,PROTO:PLAN} and digest(REPO/PROTO)==PLAN,'Unexpected program')
    latest = record(dest/'issued.json',pin)
    require(latest['study']==1011 and latest['plan']==model.PLAN and latest['methods']==model.NAMES and
            latest['code']=={k:code[k] for k in model.CODE},'Wrong issuance')
    source = dest.parent/'2026-12-19-systems-citrate-thresholds'
    prior = record(source/'scores/assessment.json',PREVIOUS)
    require(prior['study']==1009 and prior['code']=={k:code[k] for k in prior_test.CODE},'Changed 1009')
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
    output = dict(study=1011,plan=PLAN,code=code,predictions=pin,prior=PREVIOUS,panels=panels,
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
