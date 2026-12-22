"""921. Robust line loadings on nested, pair-excluded median growth errors."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_heterogeneity_score as prior

base = prior.base
source = prior.src.source
network = prior.src.network
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-factors'
PLAN = '7ff01c594655dcab5ba2751b6663e33c20b9798c399efcf4a861f12cf197359f'
PARENT = '81566832bfda71125bcea302ecf4e1c6353a5bf3db369dbf5f00fadb754d2f10'
NAMES = ['visible921','hidden921','intercept921','quadratic921','constant921',
         'displaced921','tree921','tree_intercept921','factors921']
MODES = ['intercept','quadratic','constant','displaced','full']


def exclusions(fold):
    for k in range(4):
        for h in range(k):
            excluded = (fold==k)|(fold==h)
            yield k,h,np.flatnonzero(~excluded),np.flatnonzero(excluded)


def nested(rows,raw,y,fold,median):
    """For loadings applied to k, form every h residual without seeing k or h."""
    n = len(y)
    split = fold[:n]
    x = prior.src.design(raw[:n])
    fits = np.full((4,n),np.nan)
    fits[split,np.arange(n)] = median[:n]
    for k,h,train,hold in exclusions(split):
        source.separate(rows.iloc[train],rows.iloc[hold])
        assert set(rows.iloc[train].pair).isdisjoint(rows.iloc[hold].pair)
        model = network.HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=65,
                max_leaf_nodes=11,learning_rate=.085,min_samples_leaf=100,l2_regularization=2.,
                early_stopping=False,random_state=906)
        model.fit(x[train],y[train])
        fits[k+h-split[hold],hold] = model.predict(x[hold])
    assert np.isfinite(fits).all()
    return fits


def codes(rows):
    a,b = rows.dose_a.to_numpy(),rows.dose_b.to_numpy()
    flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    keys = pd.DataFrame(dict(pair=rows.pair.to_numpy(),left=np.where(flip,b,a),
                             right=np.where(flip,a,b)))
    group = keys.groupby(list(keys),sort=True).ngroup().to_numpy()
    line = pd.factorize(rows.line,sort=True)[0]
    assert group.min()==line.min()==0 and np.issubdtype(group.dtype,np.integer)
    return group,line


def panel(group,line,values):
    tab = pd.Series(values).groupby([group[:len(values)],line[:len(values)]]).median()
    matrix = np.full((group.max()+1,line.max()+1),np.nan)
    matrix[tab.index.get_level_values(0),
           tab.index.get_level_values(1)] = tab.to_numpy()
    return matrix


def ridge(z,values,w,penalty):
    weighted = w[:,:,None]*z
    precision = z.T@weighted+np.eye(z.shape[1])*penalty
    target = np.einsum('ijk,ij->ik',weighted,values)
    return np.linalg.solve(precision,target[:,:,None])[:,:,0],precision


def weights(errors,valid,robust):
    return valid/np.hypot(1.,errors/1.5) if robust else valid.astype(float)


def fit(matrix,*,robust=True,constant=False):
    """Missing co-measurements have zero weight during every factor update."""
    centered = matrix-np.nanmedian(matrix,axis=1)[:,None]
    active = np.isfinite(centered).any(0)
    bias = np.zeros(matrix.shape[1])
    bias[active] = np.nanmedian(centered[:,active],axis=0)
    scale = np.full(len(active),4.)
    scale[active] = np.maximum(4.,1.4826*np.nanmedian(abs(centered[:,active]-bias[active]),axis=0))
    if constant:
        scale[:] = np.median(scale)
    valid = np.isfinite(matrix)
    z = np.where(valid,(centered-bias)/scale,0.)
    start = z.clip(-3,3)
    load = np.linalg.eigh(start.T@start)[1][:,-8:]*np.sqrt(len(active)/8)
    err = z
    for _ in range(6):
        pair,_ = ridge(load,z,weights(err,valid,robust),4.)
        err = z-pair@load.T
        load,_ = ridge(pair,z.T,weights(err,valid,robust).T,16.)
        err = z-pair@load.T
    return bias,scale,load


def apply(donors,bias,scale,load,row,line,offset,*,robust=True,displaced=False):
    """Update a pair's intercept and scores on its actual donor residuals only."""
    active = np.isfinite(donors)
    counts = active.sum(1)
    assert counts.min()>=3 and not active[row,line].any()
    y = np.where(active,(donors-bias)/scale,0.)
    z = np.column_stack([12/scale,load])
    w = active.astype(float)
    for iteration in range(4):
        coef,precision = ridge(z,y,w,np.r_[1.,np.full(load.shape[1],4.)])
        errors = y-coef@z.T
        if iteration<3:
            w = weights(errors,active,robust)
    intercept = 12.*coef[row,0]
    use = np.roll(load,1,axis=0) if displaced else load
    basis = np.column_stack([np.full(len(line),12.),use[line]*scale[line,None]])
    shift = np.sum(coef[row,1:]*basis[:,1:],axis=1)
    center = bias[line]+intercept+shift
    solved = np.linalg.solve(precision[row],basis[:,:,None])[:,:,0]
    uncertainty = np.sqrt(np.sum(solved*basis,axis=1))
    rms = np.sqrt(np.sum(active*(errors*scale)**2,axis=1)/counts)
    effective = w.sum(1)**2/np.sum(w*w,axis=1)
    return np.column_stack([offset,bias[line],scale[line],intercept,shift,center+offset,
                            uncertainty,rms[row],effective[row],counts[row]])


def transfer(rows,fold,fits,y,offset):
    n = len(y)
    group,line = codes(rows)
    query = group[n:]
    bank = np.zeros((len(MODES),len(query),10))
    parameters = []
    for k in range(4):
        mat = panel(group,line,y-fits[k])
        usable = np.isfinite(mat).sum(1)>=3
        focal = np.zeros(len(mat),bool)
        focal[group[:n][fold[:n]==k]] = True
        other = mat[usable&~focal]
        donors = mat[usable&focal]
        keep = np.flatnonzero(usable[query]&focal[query])
        assert len(keep)>0 and (fold[n+keep]==k).all()
        lookup = np.cumsum(usable&focal)-1
        full = fit(other)
        gaussian = fit(other,robust=False)
        common = fit(other,constant=True)
        params = [(*full[:2],np.zeros_like(full[2])),gaussian,common,full,full]
        parameters.append(np.stack([np.column_stack(p) for p in (full,gaussian,common)]))
        for j,(label,values) in enumerate(zip(MODES,params,strict=True)):
            bank[j,keep] = apply(donors,*values,lookup[query[keep]],line[n+keep],offset[keep],
                                 robust=label!='quadratic',displaced=label=='displaced')
    assert np.isfinite(bank).all()
    return bank,np.stack(parameters)


def table(x,extra,n):
    raw = np.column_stack([x,extra])
    lo,mid,hi = np.quantile(raw[:n],[.25,.5,.75],axis=0)
    scaled = np.column_stack([np.arcsinh((raw-mid)/np.maximum(hi-lo,1.)),np.ones(len(x))])
    scaled[extra[:,-1]<3,88:] = 0.
    return scaled


def calibrate(x,y,w,start,anchor,features):
    forecasts,trees = [],[]
    outputs = []
    for mode,extra in zip(MODES,features,strict=True):
        inputs = table(x,extra,len(y))
        fits = [network.train(inputs,y,w,.35,s) for s in range(9210,9213)]
        visible,hidden = start+10*np.mean(fits,axis=0)
        missing = extra[len(y):,-1]<3
        np.testing.assert_array_equal(visible[missing],hidden[missing])
        outputs.append([visible,hidden])
        forecasts.append(anchor+.5*(visible-hidden))
        if mode in ('full','intercept'):
            estimates = []
            for seed,(steps,leaves) in enumerate([(110,15),(160,9)],8850):
                tree = network.HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                        max_iter=steps,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=2.,
                        early_stopping=False,random_state=seed)
                tree.fit(inputs[:len(y)],y,sample_weight=len(y)*w)
                estimates.append(tree.predict(inputs[len(y):]))
            trees.append(start+10*np.mean(estimates,axis=0))
        print('Calibrated',mode,flush=True)
    return np.column_stack([visible,hidden,*forecasts[:-1],*trees[::-1],forecasts[-1]]),np.asarray(outputs)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_factors_plan.md'))==PLAN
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
            with np.load(prior.src.OUT/'issued'/key) as z:
                np.testing.assert_array_equal(np.r_[z['support'],z['ids']],rows.center)
                np.testing.assert_array_equal(z['start'],x[:,84])
                fold,median = z['fold'],z['fits'][:,1]
            np.testing.assert_array_equal(fold,prior.src.assignment(rows,len(y)))
            fits = nested(rows,raw,y,fold,median)
            offset = median[len(y):]-x[:,84]
            bank,params = transfer(rows,fold,fits,y,offset)
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,params=params,fits=fits,fold=fold)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),int((bank[0,:,-1]>=3).sum()),flush=True)
    x,y,w,features = zip(*blocks)
    pred,activation = calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                               np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new,exposed in zip(banks.items(),np.split(pred,[11187]),
                                            np.split(activation,[11187],axis=2),strict=True):
        network.prior.unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new,activation=exposed)
        files[name] = base.digest(target/name)
    receipt = dict(study=921,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
