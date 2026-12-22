"""974L. Connected-component sensitivity with unmodified 974 models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_consensus_score as prior
from scripts.systems_growth_consensus import (INCLUDE,archives,balance,base,design,network,
                                              packet,solve,unique)

OUT = prior.src.OUT/'linked'
PLAN = '72858c15bf15dd4885247662ab428b4ccad023d6703b15004d057d8f390b56a9'
PARENT = '8540ede73508a1d5d2671521f279fba826b15da130923db08479f4833a23f195'
NAMES = [name+'L' for name in prior.src.NAMES]


def components(rows):
    a = rows.groupby(['site','experiment','plate']).ngroup().to_numpy()
    b = rows.groupby('pair').ngroup().to_numpy()+a.max()+1
    graph = sparse.coo_matrix((np.ones(len(rows)),(a,b)),shape=(b.max()+1,)*2)
    _,labels = sparse.csgraph.connected_components(graph,directed=False)
    np.testing.assert_array_equal(labels[a],labels[b])
    membership = np.full(len(rows),-1)
    sizes = np.zeros(4,int)
    units = pd.Series(labels[a]).groupby(labels[a]).indices.values()
    for block in sorted(units,key=lambda idx:(-len(idx),idx[0])):
        k = np.argmin(sizes)
        membership[block] = k
        sizes[k] += len(block)
    assert (membership>=0).all()
    for k in range(4):
        fit,test = map(np.flatnonzero,(membership!=k,membership==k))
        assert not set(a[fit])&set(a[test]) and not set(b[fit])&set(b[test])
        assert rows.iloc[fit].site.nunique()==rows.iloc[test].site.nunique()==2
        yield fit,test


# Preserve the original fitting procedure and the literal order of every row.
def references(rows,x,y,width):
    n = len(rows)
    assert len(y)==n and np.isfinite(x).all()
    dev = np.full((n,3),np.nan)
    receiving,folds = [],{}
    for k,(train,val) in enumerate(components(rows)):
        w = balance(rows.iloc[train])
        idx = np.r_[val,n:len(x)]
        a = x[train]
        lo,mid,hi = np.quantile(a,[.25,.5,.75],axis=0)
        q,t = [np.arcsinh((z-mid)/np.maximum(1.,hi-lo)) for z in (x[idx],a)]
        heads = []
        for m in (width,x.shape[1]):
            preds = [network(t[:,:m],q[:,:m],y[train],w,seed) for seed in (9740,9741)]
            heads.append(np.mean(preds,0))
        tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
               max_iter=130,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,
               early_stopping=False,random_state=9742)
        tree.fit(t,y[train],sample_weight=len(w)*w)
        heads.append(tree.predict(q))
        p = x[idx,84,None]+10.*np.column_stack(heads)
        assert np.isnan(dev[val]).all()
        dev[val] = p[:len(val)]
        receiving.append(p[len(val):])
        folds['train'+str(k)] = train
        folds['validation'+str(k)] = val
        print('Held pairs',k,len(train),len(val),flush=True)
    preds = np.vstack([dev,np.mean(receiving,axis=0)])
    assert np.isfinite(preds).all()
    return preds,np.stack(receiving),folds


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_consensus_linked_plan.md'))==PLAN
    banks = prior.load(PARENT)
    sources = archives()
    blocks = [packet(s,k,sources) for k in ('development','held') for s in ('FF','FG')]
    frames,tables,responses,context,singles,counts,widths = zip(*blocks)
    assert len(set(widths))==1
    for dev,held in zip(frames[:2],frames[2:],strict=True):
        base.separate(dev,held)
    rows = pd.concat(frames[:2],ignore_index=True)
    x = np.vstack(tables)
    y = np.concatenate(responses[:2])
    n = len(y)
    assert n==46870 and len(x)==62017
    pred,receiving,folds = references(rows,x,y,88+widths[0])
    z = design(x,np.vstack(singles),np.vstack(context),pred)
    ref = np.column_stack([pred,pred.mean(1)])
    errors = ref[:n]-(x[:n,[84]]+10*y[:,None])
    site = rows.site.eq('FG').to_numpy()
    w = balance(rows)
    coefficients = np.zeros_like(INCLUDE,dtype=float)
    for j,use in enumerate(INCLUDE):
        coefficients[j,use] = solve(z[:n,use],errors,w,site,j!=0)
    movement = z[n:]@coefficients.T
    dest = OUT/'issued'
    dest.mkdir(parents=True)
    np.savez(dest/'training.npz',ids=rows.center.to_numpy(),pred=pred,receiving=receiving,
             features=z,beta=coefficients,**folds)
    files = {'training.npz':base.digest(dest/'training.npz')}
    first = 0
    for s,frame,count in zip(('FF','FG'),frames[2:],counts[2:],strict=True):
        r,labels,p = banks[s]
        np.testing.assert_array_equal(r.center,frame.center)
        take = slice(first,first+len(frame))
        first += len(frame)
        anchor = prior.src.prior.src.anchor(labels,p,count)
        forecasts,d = ref[n:][take],movement[take]
        new = np.column_stack([forecasts,anchor[:,None]+d[:,:3],
                               forecasts[:,-1]+d[:,-1],anchor+d[:,-1]])
        unique(np.column_stack([p,new]))
        assert new.shape==(len(r),9) and np.isfinite(new).all()
        file = s+'.npz'
        np.savez(dest/file,ids=r.center.to_numpy(),names=NAMES,values=new,anchor=anchor)
        files[file] = base.digest(dest/file)
        print(s,'change',np.quantile(d[:,-1],[.1,.5,.9]),flush=True)
    receipt = dict(study="974L",plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=prior.src.prior.src.grid.HISTORY,numpy=np.__version__,torch=torch.__version__)
    path = dest/'issued.json'
    path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(path),flush=True)


if __name__=='__main__':
    issue()
