"""893. Rebuild the 888 competition and compare joint carbon corrections."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import systems_citrate_tangent as model
from scripts.systems_citrate_auxiliary_test import checked,record,existing,extend,old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

FORECASTS = '2026-12-19-systems-citrate-tangent'
PLAN,PROTO = model.PLAN,model.PROTO
PREVIOUS = '7cd2c777a31cef8093bb2d4133cf13ae25fcd26957f03dc4e03300517c0363aa'
CODE = ('scripts/systems_citrate_tangent_test.py','tests/test_systems_citrate_tangent_test.py',*model.CODE)
REFERENCES = ['redistribute/diagonal','aux886/ridge','subsets888']


def replay(d,err,previous,extra,points):
    terms,loss,_ = extend(d,previous,extra,err)
    require(terms==[name for name,value in points] and
            np.max(abs(loss.mean(0)-[value for name,value in points]))<1.e-12,'Changed 888 point table')
    return loss


def history(dest,site,prior):
    folder = dest.parent/'2026-12-19-systems-citrate-joint-test'
    aux = dest.parent/'2026-12-19-systems-citrate-auxiliary-test'/'scores'
    subsets = dest.parent/'2026-12-19-systems-citrate-subsets'
    source = record(aux/'assessment.json',prior['prior'])
    original = record(folder/'scores/assessment.json',source['prior'])
    d,y,m,rows,roster,error,singles,_,minimum,best,total,w,freq = existing(folder,site,original)
    info = record(subsets/'issued.json',prior['predictions'])
    require(prior['predictions']==model.PARENT,'Wrong archived predictions')
    for root,entry in [(aux,source),(subsets,prior)]:
        with gzip.open(checked(root/'points.csv.gz',entry['points_sha256']),'rt') as f:
            points = [(r['method'],float(r['loss'])) for r in csv.DictReader(f) if r['site']==site]
        panel = entry['panels'][site]
        if root==aux:
            with np.load(checked(aux/(site+'_new.npz'),panel['file'])) as f:
                extra,loss,err = f['names'].tolist()[-9:],f['loss'],f['err'][:,-9:]
            require(extra==model.sets.model.NAMES,'Wrong auxiliary set')
            np.testing.assert_allclose(loss.mean(0),[v for k,v in points],rtol=0.,atol=1.e-12)
            error = np.concatenate([error,err],1)
        else:
            meta = info['sites'][site]
            with np.load(checked(subsets/(site+'_pred.npz'),meta['file'])) as f:
                np.testing.assert_array_equal(rows,f['rows'])
                extra = f['names'].tolist()
                require(str(f['roster'])==roster and extra==meta['individuals'],'Wrong subset estimates')
                error = np.concatenate([error,f['pred'].transpose(1,0,2)-y[:,None]],1)
            loss = replay(d,error,singles,extra,points)
        name,value = min(points,key=lambda x:x[1])
        if value<minimum[0]:
            best = name
        minimum = np.minimum(minimum,old.verified_minimum(loss,w))
        singles += extra
        total += len(points)
        require(total==panel['expanded']+1,'Incomplete prior competition')
    return d,y,m,rows,roster,error,singles,minimum,best,total,w,freq


def assess(dest,site,latest,prior):
    d,y,m,rows,roster,residual,singles,earlier,winner,total,w,freq = history(dest,site,prior)
    n = len(np.unique(d))
    path = dest.parent/FORECASTS/(site+'_pred.npz')
    with np.load(checked(path,latest['file'])) as f:
        np.testing.assert_array_equal(f['rows'],rows)
        require(str(f['roster'])==roster and f['names'].tolist()==model.NAMES,'Wrong new roster')
        pred = f['pred'].transpose(1,0,2)
    require(pred.shape==(len(d),len(model.NAMES),6) and pred.min()>=0 and
            np.max(abs(pred.sum(2)-m[:,None]))<1.e-12,'Invalid issued mass')
    error = np.concatenate([residual,pred-y[:,None]],axis=1)
    terms,added,groups = extend(d,singles,model.NAMES,error)
    require(len(set(terms))==len(terms) and len(groups['controls'])==51,'Wrong groups')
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
    controls = groups['controls']
    for label,bank,labels in [('individuals',people[:,:-1],names[:-1]),
                              ('controls',added[:,controls],[terms[i] for i in controls])]:
        collect('TV',label,trial,old.verified_minimum(bank,w),labels[bank.mean(0).argmin()],len(labels))
    diagnostic = REFERENCES+model.NAMES
    errors = error[:,[names.index(k) for k in diagnostic]]
    for key in diagnostic[:-1]:
        collect('TV',key,trial,w@people[:,names.index(key)],key,1)
    require(len(omissions)==n*14,'Incomplete donor deletion')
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
    latest = record(dest.parent/FORECASTS/'issued.json',pin)
    require(latest['study']==892 and latest['plan']==model.PLAN and latest['methods']==model.NAMES and
            latest['code']=={k:code[k] for k in model.CODE},'Wrong issuance')
    prior = record(dest.parent/'2026-12-19-systems-citrate-subsets/assessment.json',PREVIOUS)
    require(prior['study']==888 and prior['code']=={k:code[k] for k in model.sets.CODE},'Changed 888')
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
    keys = ['field','expanded','previous','individuals','controls']
    decisions = {k:old.decision(summary,[k]) for k in keys}
    decisions['contribution'] = old.decision(summary,[REFERENCES[0],model.NAMES[0],model.NAMES[2]])
    output = dict(study=893,plan=PLAN,code=code,predictions=pin,prior=PREVIOUS,panels=panels,
                  decisions=decisions,comparisons=len(summary),omissions=len(omitted),points=len(points))
    for label,rows in [('summary',summary),('omissions',omitted),('points',points)]:
        output[label+'_sha256'] = old.archive_csv(folder/(label+'.csv.gz'),rows)
    receipt = folder/'assessment.json'
    with receipt.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
    print('Saved',digest(receipt),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
