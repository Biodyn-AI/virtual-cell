"""906. Learn signed growth error distributions with entire pair and plate groups excluded."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scripts import systems_growth_susceptibility_score as prior

base = prior.base
network = prior.src.network
source = prior.src.prior.src
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-heterogeneity'
PLAN = '98608f26aff51a5336f383dca5da1767d34da08053d7d977841c9802aadb1e87'
PARENT = 'e52c18cdc1b25edc14ed52d617f1c49ad9651ae112f9f370792548097bbeb252'
NAMES = ['visible906','hidden906','raw906','median906','rotated906','uniform906',
         'tree906','tree_raw906','heterogeneity906']


def assignment(rows,n):
    """Keep transitive plate and pair links together. Balance counts without outcomes."""
    history = rows.iloc[:n]
    plates = history.groupby(['experiment','plate']).ngroup().to_numpy()
    pairs = history.groupby('pair').ngroup().to_numpy()+plates.max()+1
    edges = sparse.coo_matrix((np.ones(n),(plates,pairs)),shape=(pairs.max()+1,)*2)
    count,labels = sparse.csgraph.connected_components(edges,directed=False)
    component = labels[plates]
    sizes = np.bincount(component)
    loads,fold = np.zeros(4,int),np.empty(count,int)
    for k in np.argsort(-sizes,kind='stable'):
        fold[k] = np.argmin(loads)
        loads[fold[k]] += sizes[k]
    assert loads.min()>0 and np.array_equal(component,labels[pairs])
    return rows.pair.map(dict(zip(history.pair,fold[component]))).fillna(-1).to_numpy(int)


def design(raw):
    a,b = raw.transpose(1,0,2)
    half = np.sign(a[:,1]-b[:,1])[:,None]*(a-b)/2
    mean = (a+b)/2
    low = np.minimum(a[:,1],b[:,1])
    nci = np.where(low<0,low,np.minimum(a[:,1],100)*np.minimum(b[:,1],100)/100)
    return np.column_stack([mean+half,mean-half,abs(a-b),low,nci])


def crossfit(rows,raw,y):
    fold = assignment(rows,len(y))
    x = design(raw)
    estimates = np.zeros((len(rows),3))
    for k in range(4):
        fit = np.flatnonzero(fold[:len(y)]!=k)
        test = np.flatnonzero(fold==k)
        source.separate(rows.iloc[fit],rows.iloc[test])
        assert set(rows.iloc[fit].pair).isdisjoint(rows.iloc[test].pair)
        for j,tau in enumerate((.2,.5,.8)):
            model = network.HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=65,
                    max_leaf_nodes=11,learning_rate=.085,min_samples_leaf=100,l2_regularization=2.,
                    early_stopping=False,random_state=906)
            model.fit(x[fit],y[fit])
            estimates[test,j] = model.predict(x[test])
        print('Fold',k,len(fit),len(test),flush=True)
    return fold,np.sort(estimates,axis=1)


def distributions(donors,queries,start):
    """Return all empirical summaries, jointly for queries with the same matched set."""
    def loc(z):
        return np.column_stack([z[:,1],np.maximum(3.,z[:,1]-z[:,0]),np.maximum(3.,z[:,2]-z[:,1])])
    x,q = loc(donors),loc(queries)
    error = donors[:,3]-x[:,0]
    ratio = error/np.where(error<0,x[:,1],x[:,2])
    distance = ((q[:,None,:]-x)/[20,8,8])**2
    weights = 1/(1+distance.sum(2))
    def summarize(r,w,absolute=False):
        w = w/w.sum(1,keepdims=True)
        shift = r if absolute else r*np.where(r<0,q[:,[1]],q[:,[2]])
        values = q[:,[0]]-start[:,None]+shift
        order = np.argsort(values,axis=1)
        mass = np.take_along_axis(w,order,axis=1).cumsum(1)
        # Keep the lower value at an exact quantile boundary despite sum rounding.
        quantiles = [values[np.arange(len(q)),order[np.arange(len(q)),(mass<t-1.e-13).sum(1)]]
                     for t in (.1,.25,.5,.75,.9)]
        cdf = [(w*(values<=k)).sum(1) for k in (-10,-2,0,2,10)]
        return np.column_stack([q[:,0]-start,q[:,1:],*quantiles,*cdf,1/(w**2).sum(1),
                                np.full(len(q),len(x))])
    return np.stack([summarize(ratio,weights),summarize(error,weights,True),
                     summarize(np.roll(ratio,1),weights),summarize(ratio,np.ones_like(weights))])


def block(rows,raw,y,fits,start):
    n = len(y)
    assert len(rows)==len(raw)==len(start)+n and fits.shape==(len(rows),3)
    a,b = raw[:,:,3].T
    flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    groups = pd.DataFrame(dict(pair=rows.pair.to_numpy(),left=np.where(flip,b,a),
                               right=np.where(flip,a,b)))
    code = groups.groupby(list(groups)).ngroup().to_numpy()
    history = pd.DataFrame(np.column_stack([fits[:n],y])).groupby(
                [code[:n],rows.line.to_numpy()[:n]],sort=True).median()
    refs = history.groupby(level=0).indices
    donor = history.to_numpy()
    outputs = np.zeros((4,len(start),15))
    for k,j in pd.Series(code[n:]).groupby(code[n:]).indices.items():
        i = refs.get(k,[])
        if len(i)>=3:
            outputs[:,j] = distributions(donor[i],fits[n+j],start[j])
    assert np.isfinite(outputs).all()
    return outputs


def scaled_table(x,bank,n,name):
    extra = bank[dict(raw=1,rotated=2,uniform=3).get(name,0)].copy()
    if name=='median':
        extra[:,[1,2,3,4,6,7,8,9,10,11,12,13]] = 0.
    raw = np.column_stack([x,extra])
    lo,mid,hi = np.quantile(raw[:n],[.25,.5,.75],axis=0)
    table = np.column_stack([np.arcsinh((raw-mid)/np.maximum(hi-lo,1.)),np.ones(len(x))])
    table[extra[:,-1]<3,88:] = 0.
    return table


def calibrate(x,y,w,start,anchor,bank):
    def tree(table):
        estimates = []
        for seed,(steps,leaves) in enumerate([(110,15),(160,9)],8850):
            reg = network.HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                  max_iter=steps,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=2.,
                  early_stopping=False,random_state=seed)
            reg.fit(table[:len(y)],y,sample_weight=len(y)*w)
            estimates.append(reg.predict(table[len(y):]))
        return start+10*np.mean(estimates,axis=0)
    predictions,trees = [],[]
    for name in ('raw','median','rotated','uniform','full'):
        table = scaled_table(x,bank,len(y),name)
        fits = [network.train(table,y,w,.35,seed) for seed in range(9060,9063)]
        shown,hidden = start+10*np.mean(fits,axis=0)
        missing = bank[0,len(y):,-1]<3
        np.testing.assert_array_equal(shown[missing],hidden[missing])
        predictions.append(anchor+.5*(shown-hidden))
        if name in ('raw','full'):
            trees.append(tree(table))
        print('Calibrated',name,flush=True)
    return np.column_stack([shown,hidden,*predictions[:-1],*trees[::-1],predictions[-1]])


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_heterogeneity_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks,anchors = {},[],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = source.data(site,phase)
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                anchors.append(values[:,labels.index('susceptibility897')])
            fold,fits = crossfit(rows,raw,y)
            bank = block(rows,raw,y,fits,x[:,84])
            key = site+'_'+phase+'.npz'
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,fits=fits,fold=fold)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),int((bank[0,:,-1]>=3).sum()),flush=True)
    x,y,w,features = zip(*blocks)
    pred = calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                     np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new in zip(banks.items(),np.split(pred,[11187]),strict=True):
        network.prior.unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new)
        files[name] = base.digest(target/name)
    receipt = dict(study=906,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
