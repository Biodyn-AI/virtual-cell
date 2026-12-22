"""946. Robust donor-line shifts on nonlinear single-agent inhibition curves."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_transfer_score as prior
from scripts.systems_growth_factors import codes, panel
from scripts.systems_growth_transport import unique

base = prior.base
source = prior.src.source
history = prior.src.history
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-interactions'
PLAN = '2624b7fa08a9ff5648e523e122c53bf7aac927082880dbd0fbef1a0db17bf513'
PARENT = 'a0d0fdd42d0b3c9ae6943e96460bfdbbac4741be3e2f4fdc4ddc843b1e8469cb'
NAMES = ['visible946','hidden946','unit946','tangent946','unshrunk946',
         'swapped946','tree946','tree_unit946','interactions946']
MODES = ['unit','tangent','unshrunk','swapped','full']


def z(growth):
    return -2.*np.arctanh(np.clip(growth,-96.,96.)/100.)


def shrink(rows,slopes,n):
    keys = pd.MultiIndex.from_arrays([rows.line.to_numpy().repeat(2),
           rows[['first','second']].astype(str).to_numpy().ravel(),rows[['dose_a','dose_b']].to_numpy().ravel()])
    local = pd.Series(slopes[:n].ravel(),index=keys[:2*n]).groupby(level=[0,1,2]).median()
    typical = local.reindex(keys).to_numpy().reshape(-1,2)
    return (slopes+np.where(np.isnan(typical),slopes,typical))*.5


def response(m,mid,b):
    # The normalized sum of both odds equals one at the middle dose.
    a = z(mid)
    a -= np.logaddexp.reduce(a,axis=1,keepdims=True)
    loc = np.clip(m,-96.,96.)
    slope = -50.*(1.-(loc/100.)**2)*(np.exp(a)*b).sum(1)
    return loc,slope,z(m),a[:,0],a[:,1],b[:,0],b[:,1]


def evaluate(curve,t,linear):
    m,s,origin,a,c,b,d = curve
    if linear:
        return m+s*t
    return -100.*np.tanh(.5*(origin+np.logaddexp(a+b*t,c+d*t)))


def inverse(curve,y,linear):
    if linear:
        return ((y-curve[0])/curve[1]).clip(-4.,4.)
    lo,hi = np.full(len(y),-4.),np.full(len(y),4.)
    for _ in range(36):
        t = .5*(lo+hi)
        more = evaluate(curve,t,False)>y
        lo,hi = np.where(more,t,lo),np.where(more,hi,t)
    return (lo+hi)*.5


def donors(group,line,t):
    history = panel(group,line,t)
    count = np.isfinite(history).sum(1)
    history[count<3] = 0.
    q = np.nanquantile(history,[.1,.25,.5,.75,.9],axis=1)
    return q.T[group[len(t):]],count[group[len(t):]]


def transfer(rows,y,fits,fold,start):
    n = len(y)
    group,line = codes(rows)
    mid = rows[['a1','b1']].to_numpy()
    single = mid.min(1)
    expect = np.where(single<0,single,mid.clip(max=100).prod(1)/100.)
    m = np.where(fold<0,expect,fits[:,1])
    raw = (z(rows[['a2','b2']].to_numpy())-z(rows[['a0','b0']].to_numpy()))*.5
    pooled = shrink(rows,raw,n).clip(.12,2.)
    features,shifts = [],[]
    for name in MODES:
        b = {'unit':np.ones_like(raw),'unshrunk':raw.clip(.12,2.),
             'swapped':pooled[:,::-1]}.get(name,pooled)
        linear = name=='tangent'
        t = inverse(response(m[:n],mid[:n],b[:n]),y,linear)
        q,count = donors(group,line,t)
        curve = response(m[n:],mid[n:],b[n:])
        g = np.column_stack([evaluate(curve,x,linear) for x in q.T])
        features.append(np.column_stack([g-start[:,None],m[n:]-start,
            evaluate(curve,-1.,linear)-curve[0],evaluate(curve,1.,linear)-curve[0],
            np.log1p(count),q[:,2],q[:,3]-q[:,1]]))
        shifts.append(t)
    return np.stack(features),np.stack(shifts)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_interactions_plan.md'))==PLAN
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
            with np.load(history.OUT/'issued'/key) as z:
                np.testing.assert_array_equal(np.r_[z['support'],z['ids']],rows.center)
                np.testing.assert_array_equal(z['start'],x[:,84])
                fold = z['fold']
                np.testing.assert_array_equal(fold,history.assignment(rows,len(y)))
                bank,shifts = transfer(rows,y,z['fits'],fold,x[:,84])
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,shifts=shifts,fold=fold)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),shifts.shape[-1],flush=True)
    x,y,w,features = zip(*blocks)
    pred,activation = prior.src.calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                               np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new,exposed in zip(banks.items(),np.split(pred,[11187]),
                                            np.split(activation,[11187],axis=2),strict=True):
        unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new,activation=exposed)
        files[name] = base.digest(target/name)
    write_receipt(files,target)


def write_receipt(files,target):
    receipt = dict(study=946,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
