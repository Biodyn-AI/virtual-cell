"""975. Assess shared latent coordinates, masked compounds and optimistic scaling limits."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import systems_citrate_latent as model
from scripts.systems_citrate_channels_score import bound
from scripts import systems_citrate_tails_score as prior_test
from scripts.systems_citrate_tangent_test import replay
from scripts.systems_citrate_auxiliary_test import checked,record,extend,old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN,PROTO,CODE = model.PLAN,model.PROTO,model.CODE
PREVIOUS = 'b44693114f284b7b8aca4869aba726e987e42c40f93dd969ee4752e158520bf5'
REFERENCES = ['redistribute/diagonal','aux886/ridge','pools901','reference911','distribution923/center','distribution923','context934','transport939','anchor945','channels950','generator955','cumulants967','tails969']


def history(dest,site,prior):
    earlier = dest.parent/'2026-12-19-systems-citrate-cumulants'/'scores'
    previous = record(earlier/'assessment.json',prior['prior'])
    d,y,m,rows,roster,error,singles,minimum,best,total,w,freq = prior_test.history(dest,site,previous)
    folder = dest.parent/'2026-12-19-systems-citrate-tails'/'scores'
    with gzip.open(checked(folder/'points.csv.gz',prior['points_sha256']),'rt') as f:
        points = [(r['method'],float(r['loss'])) for r in csv.DictReader(f) if r['site']==site]
    panel = prior['panels'][site]
    extra = prior_test.model.NAMES
    with np.load(checked(folder/(site+'_new.npz'),panel['file'])) as f:
        require(f['names'].tolist()[-len(extra):]==extra,'Wrong 969 entries')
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


AUX_RIVALS = [*prior_test.AUX_RIVALS,'full969',*model.MODES[:-1]]


def old_aux(dest,site,current):
    parent = dest.parent/'2026-12-19-systems-citrate-tails'
    source = record(parent/'issued.json',model.PRIOR_ISSUE)
    require(source['study']==969 and source['methods']==prior_test.model.NAMES,
            'Wrong previous methods')
    with np.load(checked(parent/(site+'_pred.npz'),source['sites'][site]['file'])) as f:
        for name in ('rows','valid','compounds'):
            np.testing.assert_array_equal(f[name],current[name])
        return np.concatenate([prior_test.old_aux(parent,site,f),f['aux']],axis=2)


def auxiliary(site,d,w,freq,aux,valid,compounds):
    require(aux.shape==(len(d),len(compounds),len(AUX_RIVALS)+1) and valid.sum(1).min()>=2 and
            np.isfinite(aux).all() and aux.min()>=0 and aux.max()<=1.+1.e-12 and
            not aux[~valid].any(),'Invalid masked losses')
    people = old.average(d,aux.sum(1)/valid.sum(1,keepdims=True))
    values = w@people
    keys = AUX_RIVALS
    stats = {}
    for j,key in enumerate(compounds):
        keep = valid[:,j]
        stats[key] = dict(count=int(keep.sum()),loss=(aux[keep,j].mean(0).tolist() if keep.any() else None))
    checks,drops = [],[]
    for i,key in enumerate([*keys,'previous','field']):
        if key in ('previous','field'):
            count = 14 if key=='previous' else len(keys)
            winner = keys[values[0,:count].argmin()]
            rival = values[:,:count].min(1)
        else:
            count,winner,rival = 1,key,values[:,i]
        rec,omit = old.contrast(site,'aux',key,values[:,-1],rival,len(people),freq,winner,count)
        checks.extend(rec)
        drops.extend(omit)
    return dict(compounds=stats,intervals=checks,omissions=drops)


def assess(dest,site,latest,prior):
    d,y,m,rows,roster,residual,singles,earlier,winner,total,w,freq = history(dest,site,prior)
    n = len(np.unique(d))
    path = dest/(site+'_pred.npz')
    with np.load(checked(path,latest['file'])) as f:
        np.testing.assert_array_equal(f['rows'],rows)
        require(str(f['roster'])==roster and f['names'].tolist()==model.NAMES,'Wrong new roster')
        masked = np.concatenate([old_aux(dest,site,f),f['aux']],axis=2)
        aux = auxiliary(site,d,w,freq,masked,f['valid'],f['compounds'].tolist())
        pred = f['pred'].transpose(1,0,2)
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
    require(len(omissions)==n*25,'Incomplete donor deletion')
    # Keep the answer-dependent feasibility check outside the competition and decisions.
    optimistic = old.average(d,bound(errors[:,0],errors[:,-1]))
    checks,deletions = old.contrast(site,'bound','field',w@optimistic,minimum,n,freq,
                                    field_leader,total+len(groups['eligible']))
    diagnostic = dict(intervals=checks,omissions=deletions)
    file = dest/'scores'/(site+'_new.npz')
    with file.open('xb') as f:
        np.savez(f,loss=added,err=errors,names=reference_names,eligible=len(groups['eligible']))
    return records,omissions,points,diagnostic,aux,dict(file=digest(file),old=total,added=len(terms),
        field=total+len(groups['eligible']),expanded=total+len(terms)-1,donors=n,rows=len(d))


def run(dest,pin):
    torch.set_num_threads(1)
    code = {k:digest(REPO/k) for k in CODE}
    lock = {line[66:]:line[:64] for line in (dest/'program.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**code,PROTO:PLAN} and digest(REPO/PROTO)==PLAN,'Unexpected program')
    latest = record(dest/'issued.json',pin)
    require(latest['study']==975 and latest['plan']==model.PLAN and latest['methods']==model.NAMES and
            latest['code']=={k:code[k] for k in model.CODE},'Wrong issuance')
    source = dest.parent/'2026-12-19-systems-citrate-tails'
    prior = record(source/'scores/assessment.json',PREVIOUS)
    require(prior['study']==969 and prior['code']=={k:code[k] for k in prior_test.CODE},'Changed 969')
    folder = dest/'scores'
    folder.mkdir()
    panels,summary,omitted,points,ceilings = {},[],[],[],{}
    masked = {}
    for site in SITES:
        a,b,c,ceilings[site],masked[site],entry = assess(dest,site,latest['sites'][site],prior)
        panels[site] = entry
        summary.extend(a)
        omitted.extend(b)
        points.extend(c)
        print(site,entry,flush=True)
    require(code=={k:digest(REPO/k) for k in CODE},'Assessment changed')
    keys = ['field','expanded','previous','individuals','controls']
    decisions = {k:old.decision(summary,[k]) for k in keys}
    decisions['contribution'] = old.decision(summary,model.NAMES[:4])
    output = dict(study=975,plan=PLAN,code=code,predictions=pin,prior=PREVIOUS,panels=panels,
                  decisions=decisions,comparisons=len(summary),omissions=len(omitted),points=len(points))
    for label,rows in [('summary',summary),('omissions',omitted),('points',points)]:
        output[label+'_sha256'] = old.archive_csv(folder/(label+'.csv.gz'),rows)
    diagnostic = folder/'bound.json'
    with diagnostic.open('x') as out:
        json.dump(dict(scope='Optimistic capacities with true outcomes, never forecasts',
                       issued=pin,sites=ceilings),out,indent=2,allow_nan=False)
    output['bound_sha256'] = digest(diagnostic)
    aux = folder/'auxiliary.json'
    tests = [dict(r,endpoint='TV') for row in masked.values() for r in row['intervals']]
    with aux.open('x') as out:
        json.dump(dict(study=975,issued=pin,sites=masked,order=[*AUX_RIVALS,'full'],
                       decision=old.decision(tests,['field'])),out,indent=2,allow_nan=False)
    output['auxiliary_sha256'] = digest(aux)
    receipt = folder/'assessment.json'
    with receipt.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
    print('Saved',digest(receipt),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
