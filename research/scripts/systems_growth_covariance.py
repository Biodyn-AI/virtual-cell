"""956. Predict the missing center by conditioning on observed donor response grids."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_geometry_score as prior
from scripts.systems_growth_heterogeneity import assignment
from scripts.systems_growth_transfer import calibrate
from scripts.systems_growth_transport import unique

base = prior.base
source = prior.src.source
grid = prior.src
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-covariance'
PLAN = '0a068e75e0b2e8d012670a3111829ebf1f52b70fcfbe1c019be9a822f1b113b3'
PARENT = '7f39ee23ff12348b255ce12259ea7b9d8426c430895e8584c341040712fba5d4'
NAMES = ['visible956','hidden956','middle956','conditional956','independent956',
         'reversed956','tree956','tree_middle956','covariance956']


def basis(rows):
    """Truncate the global covariance and retain omitted variation within each line."""
    _,lines,positions = rows.shape
    visible = np.isfinite(rows)
    count = visible.sum(0).clip(min=1)
    center = np.ma.median(np.ma.masked_invalid(rows),axis=0).filled(0.)
    dev = np.where(visible,rows-center,0.)
    scale = np.sqrt((dev**2).sum(0)/count).clip(min=5.)
    x = (dev/scale/np.sqrt(count)).reshape(len(rows),-1)
    gram = x.T@x
    values,vectors = np.linalg.eigh(gram)
    L = vectors[:,-16:]*np.sqrt(values[-16:].clip(min=0))
    remain = (gram-L@L.T).reshape(lines,positions,lines,positions)
    i = np.arange(lines)
    return center,scale,L.reshape(lines,positions,-1),remain[i,:,i,:]+.2*np.eye(positions)


def condition(load,noise,index,z,middle):
    """Only unobserved lines will be queried. No within-line noise carries across."""
    center = load.shape[1]//2
    cols = slice(center,center+1) if middle else slice(None)
    a = load[index,cols]
    inv = np.linalg.solve(noise[index,cols,cols],a)
    precision = np.eye(load.shape[2])+np.einsum('ijk,ijl->kl',a,inv)
    posterior = np.linalg.inv(precision)
    mean = posterior@np.einsum('ijk,ij->k',inv,z[:,cols])
    target = load[:,center]
    variance = noise[:,center,center]+np.sum((target@posterior)*target,axis=1)
    return target@mean,np.sqrt(variance)


def apply(fit,values,donors,targets,difference,mode):
    location,scale,load,noise = fit
    c = location.shape[1]//2
    obs = values[:,[4]] if mode==0 else values
    z = (obs-location[donors])/scale[donors]
    if mode==2:
        shift = np.zeros(len(location))
        sd = np.sqrt((load[:,c]**2).sum(1)+noise[:,c,c])
    else:
        shift,sd = condition(load,noise,donors,z[:,::-1] if mode==3 else z,mode==1)
    med = np.median(values,axis=0)
    if mode==0:
        med[np.arange(9)!=4] = 0.
    mu,s = location[targets,c],scale[targets,c]
    delta = s*shift[targets]
    return np.column_stack([difference,mu,s,delta,difference+mu+delta,s*sd[targets],
                            np.full(len(targets),np.log1p(len(donors))),np.tile(med,(len(targets),1))])


def transfer(rows,raw,growth,start):
    n = len(growth)
    fold = assignment(rows,n)
    g,line = grid.codes(rows)
    flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    expected = grid.independent(raw[:,:,:3])
    resid = growth-expected[:n]
    resid[flip[:n]] = resid[flip[:n]].swapaxes(1,2)
    collapsed = pd.DataFrame(resid.reshape(n,9)).groupby([g[:n],line[:n]]).median()
    matrices = np.full((g.max()+1,line.max()+1,9),np.nan)
    matrices[tuple(collapsed.index.to_frame(index=False).to_numpy().T)] = collapsed.to_numpy()
    split = np.full(len(matrices),-1)
    split[g] = fold
    np.testing.assert_array_equal(split[g],fold)
    features = np.zeros((5,len(start),16))
    count = np.zeros(len(start),int)
    query = pd.Series(g[n:]).groupby(g[n:]).indices
    for k in range(4):
        learn = (split>=0)&(split!=k)
        source.separate(rows.iloc[:n].iloc[learn[g[:n]]],rows.iloc[fold==k])
        joint = basis(matrices[learn])
        middle = basis(matrices[learn,:,4:5])
        for pair in np.flatnonzero(split==k):
            if pair not in query:
                continue
            j = query[pair]
            i = np.flatnonzero(np.isfinite(matrices[pair,:,4]))
            assert not np.isin(line[n+j],i).any()
            count[j] = len(i)
            if len(i)<3:
                continue
            for mode in range(5):
                features[mode,j] = apply(middle if mode==0 else joint,matrices[pair,i],i,line[n+j],
                                           expected[n+j,1,1]-start[j],mode)
    assert np.isfinite(features).all()
    return features,count,fold


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_covariance_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks,anchors = {},[],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = source.data(site,phase)
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                anchors.append(.5*(values[:,labels.index('no_noise897')]+values[:,labels.index('raw906')]))
            key = site+'_'+phase+'.npz'
            with np.load(grid.archived(site,'history')) as f:
                growth = grid.select(rows.iloc[:len(y)],f,y)
            bank,count,fold = transfer(rows,raw,growth,x[:,84])
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,donors=count,fold=fold)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),int((count<3).sum()),flush=True)
    x,y,w,features = zip(*blocks)
    pred,activation = calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                               np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,labels,old)),new,exposed in zip(banks.items(),np.split(pred,[11187]),
                                            np.split(activation,[11187],axis=2),strict=True):
        unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new,activation=exposed)
        files[name] = base.digest(target/name)
    receipt = dict(study=956,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=grid.HISTORY,numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
