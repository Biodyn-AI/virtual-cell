"""897. Estimate growth sensitivity slopes within each unordered drug pair."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_surface_score as prior

base = prior.base
network = prior.src.context.src
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-susceptibility'
PLAN = 'c235096d8427387625c54e8acc3482fc5e898cc233177b724036a6132d29ff3f'
PARENT = 'a78a3d85d90c6fa19f7954cd92146a1411eed5dab0c9c7ff2d40a9cb8d0058a3'
NAMES = ['visible897','hidden897','location897','rotated897','no_noise897','uniform897',
         'tree897','tree_location897','susceptibility897']


def offset(x):
    middle = x[:,[1,4]]
    low = middle.min(1)
    nci = np.where(low<0,low,np.minimum(middle,100).prod(1)/100)
    return np.column_stack([np.zeros(len(x)),nci,low])


def local(x,y,q,start,uniform=False):
    """One fit per receiving profile. Reuse its smoother for all target definitions."""
    center = np.median(x,axis=0)
    scale = np.maximum(10.,1.4826*np.median(abs(x-center),axis=0))
    def design(a):
        return np.column_stack([np.ones(len(a)),np.clip((a-center)/scale,-4.,4.)])
    z,v = design(x),design(q)
    d2 = ((v[:,None,:]-z)**2).sum(2)
    w = np.ones_like(d2) if uniform else 1./(1.+d2/6)
    weight = w/w.sum(1,keepdims=True)
    rhs = z.T*w[:,None,:]
    inv = np.linalg.inv(rhs@z+np.diag([0.]+[8.]*6))
    solver = inv@rhs
    # Leave-one-line residuals under fixed preprocessing. The intercept is free.
    leverage = (solver*z.T).sum(1)
    target_h = np.einsum('bi,bij,bj->b',v,inv,v)
    assert leverage.max()<1 and target_h.min()>=0
    targets = y[:,None]-offset(x)
    m = np.median(targets,axis=0)
    delta = (targets-m).clip(-60.,60.)
    def estimate(t):
        intercept = weight@t
        slope_fit = solver@t
        loc = intercept+m+offset(q)-start[:,None]
        shift = np.einsum('bi,bij->bj',v,slope_fit)-intercept
        def rms(err):
            return np.sqrt(np.mean(err**2,axis=1))
        flat = rms((t-intercept[:,None,:])/(1-weight[:,:,None]))
        residual = rms((t-z@slope_fit)/(1-leverage[:,:,None]))
        return np.column_stack([loc,shift,flat,residual,residual*np.sqrt(1+target_h[:,None]),
              1/(weight**2).sum(1),target_h,np.sqrt(d2.min(1)),np.full(len(q),len(x)),
              np.sqrt(d2.mean(1))])
    return estimate(delta),estimate(np.roll(delta,1,axis=0))


def block(rows,raw,y,start):
    """Align both agents and their doses before grouping. One support row per line."""
    n = len(y)
    assert len(raw)==len(rows)==len(start)+n and raw.shape[1:]==(2,4)
    first,second = rows[['first','second']].astype(str).to_numpy().T
    flip = first>second
    agents = np.where(flip[:,None,None],raw[:,::-1,:],raw)
    singles = agents[:,:,:3].reshape(-1,6)
    tags = pd.DataFrame(dict(a=np.where(flip,second,first),b=np.where(flip,first,second),
                             da=agents[:,0,3],db=agents[:,1,3]))
    codes = tags.groupby(list(tags)).ngroup().to_numpy()
    cols = list('ABCDEF')
    history = pd.DataFrame(singles[:n],columns=cols).assign(group=codes[:n],
              line=rows.line.to_numpy()[:n],growth=y)
    source = history.groupby(['group','line'],sort=True).median().reset_index()
    index = source.groupby('group').indices
    donor = source[cols+['growth']].to_numpy()
    bank = np.zeros((3,len(start),20))
    for k,j in pd.Series(codes[n:]).groupby(codes[n:]).indices.items():
        i = index.get(k,[])
        if len(i)<3:
            continue
        x,t = donor[i,:6],donor[i,-1]
        q = singles[j+n]
        bank[0,j],bank[1,j] = local(x,t,q,start[j])
        bank[2,j] = local(x,t,q,start[j],True)[0]
    assert np.isfinite(bank).all()
    return bank


def variant(bank,name):
    x = bank[dict(rotated=1,uniform=2).get(name,0)].copy()
    if name=='location':
        x[:,[3,4,5,9,10,11,12,13,14,16]] = 0
    if name=='no_noise':
        x[:,6:] = 0
    return x


def scaled_table(x,bank,n,name):
    raw = np.column_stack([x,variant(bank,name)])
    lo,mid,hi = np.quantile(raw[:n],[.25,.5,.75],axis=0)
    table = np.column_stack([np.arcsinh((raw-mid)/np.maximum(hi-lo,1.)),np.ones(len(x))])
    # Missing histories must match the masked input exactly after centering.
    table[bank[0,:,18]<3,88:] = 0.
    return table


def calibrate(x,y,w,start,recovery,bank):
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
    for name in ('location','rotated','no_noise','uniform','full'):
        table = scaled_table(x,bank,len(y),name)
        fits = [network.train(table,y,w,.35,seed) for seed in range(8970,8974)]
        shown,hidden = start+10*np.mean(fits,axis=0)
        missing = bank[0,len(y):,18]<3
        np.testing.assert_array_equal(shown[missing],hidden[missing])
        predictions.append(recovery+.5*(shown-hidden))
        if name in ('location','full'):
            trees.append(tree(table))
        print('Calibrated',name,flush=True)
    return np.column_stack([shown,hidden,*predictions[:-1],*trees[::-1],predictions[-1]])


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/repeat_systems_growth_susceptibility_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks,anchors = {},[],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = prior.src.data(site,phase)
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                anchors.append(values[:,labels.index('recovery')])
            bank = block(rows,raw,y,x[:,84])
            key = site+'_'+phase+'.npz'
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),int((bank[0,:,18]>=3).sum()),flush=True)
    x,y,w,features = zip(*blocks)
    pred = calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                     np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new in zip(banks.items(),np.split(pred,[11187]),strict=True):
        network.prior.unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new)
        files[name] = base.digest(target/name)
    receipt = dict(study=897,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
