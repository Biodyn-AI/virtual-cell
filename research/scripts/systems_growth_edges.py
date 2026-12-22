"""968. Estimate line-specific marginal curves from historical partner edges."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_covariance_score as prior
from scripts.systems_growth_heterogeneity import assignment
from scripts.systems_growth_transfer import calibrate
from scripts.systems_growth_transport import unique

base = prior.base
source = prior.src.source
grid = prior.src.grid
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-edges'
PLAN = '5d2e6227b549f563297b9702680a434a740fe81a9ce3fd837495957ae9bf1013'
PARENT = 'b200e956e3a6e224939a4bbb538148e2eb8121aa4115397f16b7f4a4da59ff15'
NAMES = ['visible968','hidden968','center968','high968','no_pair968','shifted968',
         'tree968','tree_center968','edges968']
LEADERS = [('old231.dose_ordered','geometry951'),('pair891','pool933')]


def catalog(key,partner,curve,p,size):
    """One contribution per other partner. Columns hold unnormalized moments."""
    correction = (100.-p).clip(-50.,50.)[:,None]*(curve/100.).clip(0,1.3)
    response = (curve+correction).clip(-100.,160.)
    weights = 1./(1.+((p-100.)/25.)**2)
    unique_rows = pd.DataFrame(np.column_stack([response,weights])).groupby([key,partner]).median()
    idx = unique_rows.index.get_level_values(0)
    values = unique_rows.to_numpy()
    terms = np.column_stack([values[:,:3],values[:,1]**2,np.ones(len(values))])
    return np.column_stack([np.bincount(idx,values[:,3]*v,minlength=size) for v in terms.T])


def profiles(table,key,singles,middle):
    entry = table[key]
    total = entry[:,4]
    delta = (entry[:,:3]-singles*total[:,None])/(2.+total[:,None])
    if middle:
        delta[:,[0,2]] = 0.
    # A single distinct partner has no empirical spread.
    variance = (entry[:,3]*total-entry[:,1]**2)/np.maximum(total,1.e-12)**2
    variance[abs(variance)<1.e-9] = 0.
    assert variance.min(initial=0.)>=0.
    return np.column_stack([delta,np.sqrt(variance),np.log1p(total)])


def edges(rows,raw,growth,fold,line):
    n = len(growth)
    drugs = rows[['first','second']].astype(str).to_numpy()
    agents = pd.DataFrame(dict(agent=drugs.ravel(),dose=raw[:,:,3].ravel())).groupby(
        ['agent','dose'],sort=True).ngroup().to_numpy()
    width = line.max()+1
    key = agents*width+np.repeat(line,2)
    rotated = agents*width+np.repeat((line+1)%width,2)
    partner = drugs[:n,::-1].ravel()
    output = np.empty((4,len(key),5))
    # Place the focal drug along rows. For the other arm transpose the grid.
    grids = np.stack([growth,growth.transpose(0,2,1)],axis=1).reshape(-1,3,3)
    companion = raw[:n,::-1,:3].reshape(-1,3)
    observed = raw[:,:,:3].reshape(-1,3)
    for k in np.unique(fold):
        keep = fold[:n]!=k
        target = fold==k
        learn,test = rows.iloc[:n].loc[keep],rows.loc[target]
        source.separate(learn,test)
        assert set(learn.pair).isdisjoint(test.pair)
        train = np.repeat(keep,2)
        q = np.repeat(target,2)
        for j,pos in enumerate((1,2,0)):
            y = grids[:,[1,1,1],1] if j==0 else grids[:,:,pos]
            table = catalog(key[:2*n][train],partner[train],y[train],companion[train,pos],
                            width*(agents.max()+1))
            output[j,q] = profiles(table,key[q],observed[q],j==0)
            if pos==0:
                output[3,q] = profiles(table,rotated[q],observed[q],False)
    return output.reshape(4,len(rows),2,5)


def transfer(rows,raw,growth,start):
    n = len(growth)
    assert raw.shape==(len(rows),2,4) and len(rows)==n+len(start)
    assert growth.shape==(n,3,3) and np.isfinite(growth).all() and np.isfinite(raw).all()
    fold = assignment(rows,n)
    group,line = grid.codes(rows)
    features = edges(rows,raw,growth,fold,line)
    independent = grid.independent(raw[n:,:,:3])[:,1,1]
    result = []
    order = np.sign(raw[n:,1,1]-raw[n:,0,1])[:,None]
    for f in features:
        effective = grid.independent(raw[:,:,:3]+f[:,:,:3])[:,1,1]
        a,b = f[n:].transpose(1,0,2)
        mean,step = (a+b)/2.,order*(a-b)/2.
        excess = growth[:,1,1]-effective[:n]
        donor = pd.Series(excess).groupby([group[:n],line[:n]]).median()
        by_pair = donor.groupby(level=0)
        quantiles = by_pair.quantile([.1,.5,.9]).unstack()
        summary = quantiles.reindex(group[n:],fill_value=0.).to_numpy()
        count = by_pair.size().reindex(group[n:],fill_value=0).to_numpy()
        summary = np.column_stack([summary,np.log1p(count)])
        summary[count<3] = 0.
        result.append(np.column_stack([mean+step,mean-step,effective[n:]-start,
                                       effective[n:]-independent,summary]))
    center,high,full,shifted = result
    no_pair = full.copy()
    no_pair[:,12:] = 0.
    bank = np.stack([center,high,no_pair,shifted,full])
    assert np.isfinite(bank).all()
    return bank,count,fold


def anchor(labels,p,count):
    choice = LEADERS[int(np.median(count)>=30)]
    return p[:,[labels.index(k) for k in choice]].mean(1)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_edges_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks,anchors = {},[],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = source.data(site,phase)
            key = site+'_'+phase+'.npz'
            with np.load(grid.archived(site,'history')) as f:
                growth = grid.select(rows.iloc[:len(y)],f,y)
            bank,count,fold = transfer(rows,raw,growth,x[:,84])
            with np.load(prior.src.OUT/'issued'/key) as before:
                np.testing.assert_array_equal(before['donors'],count)
                np.testing.assert_array_equal(before['fold'],fold)
                np.testing.assert_array_equal(before['ids'],rows.center.to_numpy()[len(y):])
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                anchors.append(anchor(labels,values,count))
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,donors=count,fold=fold)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),float(np.median(count)),flush=True)
    x,y,w,features = zip(*blocks)
    pred,activation = calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                               np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new,exposed in zip(banks.items(),np.split(pred,[11187]),
                                            np.split(activation,[11187],axis=2),strict=True):
        unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new,activation=exposed)
        files[name] = base.digest(target/name)
    receipt = dict(study=968,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=grid.HISTORY,numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    with dest.open('x') as out:
        print(json.dumps(receipt,indent=2,allow_nan=False),file=out)
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
