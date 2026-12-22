"""940. Transfer time-varying errors from other historical plates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
import torch

from scripts import systems_growth_contextual_score as prior
from scripts import systems_growth_context as network
from scripts.systems_growth_factors import codes
from scripts.systems_growth_transport import unique

source = prior.src.source
history = prior.src.history
base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-transfer'
PLAN = 'a0704cbb786c8f0f8140602bbc656d0b84e02c9e0b938f278a2ae089a31a20b7'
PARENT = 'ec273212653718e0edaa4faa0d18a44e288635609813ef3a1533393215ef3ac6'
NAMES = ['visible940','hidden940','static940','independent940','intercept940',
         'shifted940','tree940','tree_static940','transfer940']
MODES = ['static','independent','intercept','full']


def design(rows,median):
    """Place adjacent dates of one trajectory in consecutive coefficient positions."""
    n = len(rows)
    pair,line = codes(rows)
    ids = rows[['first','second']].astype(str).to_numpy().ravel()
    doses = rows[['dose_a','dose_b']].to_numpy().ravel()
    agents = pd.DataFrame(dict(id=ids,dose=doses)).groupby(['id','dose']).ngroup().to_numpy()
    interaction = line.repeat(2)*(agents.max()+1)+agents
    day = (pd.to_datetime(rows.date,format='%m/%d/%Y')-pd.Timestamp('2010-01-01')).dt.days.to_numpy()
    one = np.ones(n)
    partner = (rows[['b1','a1']].to_numpy()/100.).clip(.15,1.)
    slope = ((median-65.)/40.).clip(-2.,1.5)
    groups = [(line,one,20.),(pair,one,4.),(interaction,partner,6.),(line,one,12.),
              (line,slope,24.),(agents,partner,16.),(interaction,partner,8.)]
    indices,values,gaps,penalties,successors = [],[],[],[],[]
    offset = 0
    for j,(group,weight,penalty) in enumerate(groups):
        date = np.zeros(len(group),dtype=int) if j<3 else day.repeat(len(group)//n)
        pairs,code = np.unique(np.column_stack([group,date]),axis=0,return_inverse=True)
        start = np.r_[True,np.diff(pairs[:,0])!=0]
        gap = np.where(start,0,np.r_[0,np.diff(pairs[:,1])])
        successor = np.arange(len(gap))+1
        successor[np.roll(start,-1)] = np.flatnonzero(start)
        indices.append(code.reshape(n,-1)+offset)
        values.append(weight)
        gaps.append(gap)
        penalties.append(np.full(len(gap),penalty))
        successors.append(successor+offset)
        offset += len(gap)
    return tuple(map(np.column_stack,(indices,values)))+tuple(map(np.concatenate,(penalties,gaps,successors)))


def precision(penalty,gap,independent):
    """Expand stationary first-order innovations. A zero gap starts a new key."""
    r = np.zeros(len(gap)) if independent else np.where(gap>0,np.exp(-gap/45.),0.)
    off = -penalty*r/(1-r*r)
    diagonal = penalty-off*r
    diagonal[:-1] -= off[1:]*r[1:]
    return sparse.diags([off[1:],diagonal,off[1:]],[-1,0,1],format='csr')


def fit(x,prior_precision,response,width):
    """Keep the observation design sparse and apply its normal matrix implicitly."""
    states = []
    error = np.zeros(len(width))
    beta = np.zeros(x.shape[1])
    xt,x2 = x.T,x.power(2).T
    for step in range(4):
        w = (10./width)**2/np.hypot(1.,error/(1.5*width))
        gram = LinearOperator(prior_precision.shape,matvec=lambda b:xt@(w*(x@b))+prior_precision@b,
                              dtype=np.float64)
        diagonal = x2@w+prior_precision.diagonal()
        pre = LinearOperator(gram.shape,matvec=lambda b:b/diagonal,dtype=np.float64)
        target = xt@(w*response)
        beta,status = cg(gram,target,x0=beta,M=pre,rtol=1.e-9,atol=1.e-12,maxiter=1500)
        if status or np.linalg.norm(gram@beta-target)>1.01e-9*np.linalg.norm(target)+1.e-11:
            raise RuntimeError(f'Normal equations failed at step {step}, status {status}')
        states.append(beta.copy())
        error = response-x@beta
    return np.stack(states)


def transfer(rows,y,fits,fold,start):
    n = len(y)
    assert (fold[:n]>=0).all() and len(fits)==len(rows)==len(y)+len(start)
    lo,mid,hi = fits.T
    a,b = rows.a1.to_numpy(),rows.b1.to_numpy()
    low = np.minimum(a,b)
    independent = np.where(low<0,low,np.minimum(a,100)*np.minimum(b,100)/100.)
    median = np.where(fold<0,independent,mid)
    width = np.where(fold<0,20.,((hi-lo)/1.6832).clip(6.,40.))
    index,weights,penalty,gap,shift = design(rows,median)
    blocks,states = [],[]
    def apply(beta,x):
        terms = np.add.reduceat(x[n:]*beta[index[n:]],[0,1,2,4,5,6,8],axis=1)
        total = terms.sum(1)
        return np.column_stack([terms,total,median[n:]-start,width[n:],median[n:]+total-start])
    for name in MODES:
        terms = weights.copy()
        if name=='static':
            terms[:,4:] = 0.
        if name=='intercept':
            terms[:,5] = 0.
        col = index[:n].ravel()
        design0 = sparse.csr_matrix((terms[:n].ravel(),col,np.arange(0,len(col)+1,10)),
                                    shape=(n,len(penalty)))
        design0.eliminate_zeros()
        history0 = fit(design0,precision(penalty,gap,name=='independent'),y-median[:n],width[:n])
        states.append(history0)
        if name=='full':
            blocks.append(apply(history0[-1][shift],terms))
        blocks.append(apply(history0[-1],terms))
    return np.stack(blocks),np.stack(states)


def calibrate(x,y,w,start,anchor,features):
    forecasts,trees,outputs = [],[],[]
    for name,extra in zip([*MODES[:-1],'shifted','full'],features,strict=True):
        raw = np.column_stack([x,extra])
        lo,mid,hi = np.quantile(raw[:len(y)],[.25,.5,.75],axis=0)
        inputs = np.column_stack([np.arcsinh((raw-mid)/np.maximum(hi-lo,1.)),np.ones(len(x))])
        fits = [network.train(inputs,y,w,.35,s) for s in range(9400,9403)]
        visible,hidden = start+10*np.mean(fits,axis=0)
        outputs.append([visible,hidden])
        forecasts.append(anchor+.5*(visible-hidden))
        if name in ('full','static'):
            estimates = []
            for seed,(steps,leaves) in enumerate([(110,15),(160,9)],8850):
                tree = network.HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                        max_iter=steps,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=2.,
                        early_stopping=False,random_state=seed)
                tree.fit(inputs[:len(y)],y,sample_weight=len(y)*w)
                estimates.append(tree.predict(inputs[len(y):]))
            trees.append(start+10*np.mean(estimates,axis=0))
        print('Calibrated',name,flush=True)
    return np.column_stack([visible,hidden,*forecasts[:-1],*trees[::-1],forecasts[-1]]),np.asarray(outputs)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_transfer_plan.md'))==PLAN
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
                bank,params = transfer(rows,y,z['fits'],fold,x[:,84])
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,params=params,fold=fold)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),params.shape[-1],flush=True)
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
    receipt = dict(study=940,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
