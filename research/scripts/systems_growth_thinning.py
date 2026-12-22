"""988. Learn on thinned analogs and abstain without observed transfer records."""
import json
from pathlib import Path
import numpy as np
import torch
from scripts import systems_growth_neighbors_score as prior
from scripts import systems_growth_geometry as grid
from scripts.systems_growth_context import train

base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-thinning'
PARENT = 'c745d122572fd3b3d5342c9fc34abfe793cfb3e69c24aaae131255b2d33499c5'
PLAN = 'f334971c1c5c67876ff53014a5a5ae953164411838ca62e7649c5a1eac15d791'
NAMES = ['visible988','hidden988','raw988','hard988','unthinned988','binary988',
         'previous988','low988','partner988','thinning988']


def coverage(history,query):
    all_partners,observed = {},{}
    for a,b,da,db,line in history[['first','second','dose_a','dose_b','line']].itertuples(index=False,name=None):
        for drug,dose,other in [(a,da,b),(b,db,a)]:
            all_partners.setdefault((drug,dose),set()).add(other)
            observed.setdefault((drug,dose,line),set()).add(other)
    def rate(drug,dose,line,other):
        count = len(all_partners.get((drug,dose),set())-{other})
        return len(observed.get((drug,dose,line),set())-{other})/max(1,count)
    return np.array([[rate(a,da,line,b),rate(b,db,line,a)]
        for a,b,da,db,line in query[['first','second','dose_a','dose_b','line']].itertuples(index=False,name=None)])


def standardize(x,z,n,train_views):
    q1,med,q3 = np.percentile(np.column_stack([x[:n],z[:n]]),[25,50,75],axis=0)
    def view(a,b):
        values = np.arcsinh((np.column_stack([a,b])-med)/np.maximum(1.,q3-q1))
        exposed = np.column_stack([values,np.ones(len(b))])
        exposed[b[:,11]==0,88:] = 0.
        return exposed
    return np.vstack([*[view(x[:n],t) for t in train_views],view(x[n:],z[n:])])


def predict(anchor,old,low,raw,k,n,activation):
    def effect(index):
        a,b = activation[index].T
        return .5*(a-b)
    scale = k/(k+8.)*n/(n+8.)
    shift = scale*effect(1)
    return np.column_stack([activation[1],anchor+raw,anchor+raw*(k>0),
             anchor+scale*effect(0),anchor+effect(1),old+shift,low+shift,anchor,anchor+shift])


def build(site,phase):
    rows,raw,y,x,start,w = grid.source.data(site,phase)
    n = len(y)
    with np.load(prior.src.OUT/'issued'/(site+'_'+phase+'.npz')) as z:
        np.testing.assert_array_equal(rows.center.iloc[:n],z['support'])
        np.testing.assert_array_equal(rows.center.iloc[n:],z['ids'])
        np.testing.assert_array_equal(x[:,84],z['start'])
        features = [z['features'][-1]]
        counts = z['donors']
        if phase=='development':
            with np.load(grid.archived(site,'history')) as f:
                growth = grid.select(rows.iloc[:n],f,y)
            group,line = grid.codes(rows)
            matrix = prior.src.panel(raw,growth,group,line)
            distance = prior.src.distances(matrix,z['focus'])[-1]
            expected = grid.independent(raw[n:,:,:3])[:,1,1]
            for step in (2,4):
                features.append(prior.src.transfer(matrix,group[n:],line[n:],
                    z['neighbors'][-1,:,::step],distance,expected,x[:,84]))
    rates = coverage(rows.iloc[:n],rows.iloc[n:])
    return x,start,w,np.stack(features),counts,rates,rows.center.to_numpy()[n:]


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_thinning_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks = {},[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            info = build(site,phase)
            blocks.append(info)
            x,start,w,views,n,rates,ids = info
            key = site+'_'+phase+'.npz'
            np.savez(target/key,ids=ids,views=views,donors=n,rates=rates)
            files[key] = base.digest(target/key)
            print(key,views.shape,len(ids),flush=True)
    predictors,targets,weights,views,counts,rates,ids = zip(*blocks)
    x = np.vstack(predictors)
    train_views = np.concatenate(views[:2],axis=1)
    y,w = np.concatenate(targets[:2]),np.concatenate(weights[:2])
    z = np.vstack([train_views[0],views[2][0],views[3][0]])
    activation = []
    for copies in (1,3):
        inputs = standardize(x,z,len(y),train_views[:copies])
        fits = [train(inputs,np.tile(y,copies),np.tile(w,copies)/copies,.35,seed) for seed in range(9880,9883)]
        activation.append(x[len(y):,84,None]+10*np.mean(fits,axis=0).T)
        print('Calibrated',copies,flush=True)
    for i,(site,(rows,labels,p)) in enumerate(banks.items()):
        j = i+2
        np.testing.assert_array_equal(ids[j],rows.center)
        def take(name):
            return p[:,labels.index(name)]
        select = (1.-rates[j]).sum(1)<=1/9+1.e-14
        low = take('low979')
        anchor = np.where(select,.5*(take('linear979')+take('uncorrected979')),low)
        delta = take('neighbors984')-take('switch984')
        k = views[j][0,:,11]
        acts = np.split(np.stack(activation),[11187],axis=1)[i]
        values = predict(anchor,take('switch984'),low,delta,k,counts[j],acts)
        np.testing.assert_array_equal(values[k==0,-1],anchor[k==0])
        assert np.isfinite(values).all()
        prior.unique(np.column_stack([p,values]))
        key = site+'.npz'
        np.savez(target/key,ids=ids[j],values=values,names=NAMES,activation=acts,
                 donors=counts[j],active=select)
        files[key] = base.digest(target/key)
        print(site,int(select.sum()),'abstain',int((k==0).sum()),flush=True)
    issue = dict(study=988,code=base.digest(Path(__file__)),plan=PLAN,parent=PARENT,
                 history=grid.HISTORY,files=files,numpy=np.__version__,torch=torch.__version__)
    path = target/'issued.json'
    path.write_text(json.dumps(issue,indent=2,allow_nan=False)+'\n')
    print(base.digest(path),flush=True)


if __name__=='__main__':
    issue()
