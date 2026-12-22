"""919. Estimate CD4 transfer weights by withholding local reference measurements."""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
import torch

from scripts import systems_cd4_neighborhood as local
from scripts import systems_cd4_shared as net
from scripts import systems_cd4_transport_test as transport
from scripts.systems_cd4_transfer import inputs,check


PLAN = '4734f6f81e9e9f81665f41abc239395baedc5417dc3219225b2c91be86012975'
ISSUE = '165ed965092a2b198d64ad9da45e648338a8be00c8c4925335040b4bfdcc1268'
NAMES = ['reliable920/'+k for k in ('joint','solo','person','full','proxy','fixed')]+['reliable920']


def partition(n):
    rng = np.random.default_rng(919)
    return np.stack([rng.permutation(128) for _ in range(n)])


def mask(x,y,q,order,k):
    check(0<=k<8 and order.shape==y.shape==(len(q),128),'Wrong fold')
    hold = order[:,16*k:16*(k+1)]
    train = np.delete(order,np.s_[16*k:16*(k+1)],axis=1)
    idx = np.arange(len(y))[:,None],train
    u = [np.vstack([v[h],z]) for v,h,z in zip(x,hold,q,strict=True)]
    return x[idx],y[idx],u


def moments(pred,held):
    check(pred.shape==(*held.shape,3) and held.shape[1:]==(8,16),'Wrong reference dimensions')
    ranks = inputs.ranks(held.transpose(2,0,1)).transpose(1,2,0)
    residual = pred-pred.mean(2,keepdims=True)-((ranks-.5)*16/15)[:,:,:,None]
    return np.einsum('nijk,nijl->nkl',residual,residual)/128


def optimum(gram):
    w,_ = transport.combine(gram)
    # Check the active-set solution against a constrained optimizer.
    h = gram+transport.PENALTY*np.eye(len(w))
    alt = minimize(lambda v:v@h@v,np.full(len(w),1/len(w)),method='SLSQP',
                   jac=lambda v:2*h@v,bounds=[(0.,1.)]*len(w),
                   constraints={'type':'eq','fun':lambda v:v.sum()-1},options={'ftol':1.e-14})
    check(alt.success and abs(alt.fun-w@h@w)<1.e-10,'Weight optimum')
    return w


def weights(gram):
    mean = gram.mean(0)
    def restricted(i):
        w = np.zeros(3)
        w[[0,i]] = optimum(mean[np.ix_([0,i],[0,i])])
        return w
    return optimum(mean),np.stack([optimum(g) for g in gram]),restricted(1),restricted(2)


def attenuate(w):
    return w*2/3+np.array([1/3,0.,0.])


def networks(folder):
    receipt = inputs.read(folder/'issued.json',ISSUE)
    check(receipt['lock']==net.program(folder) and receipt['plan']==net.PLAN,'Network issue')
    models = []
    for seed in net.SEEDS:
        for separate in [False,True]:
            key = f'weights{seed}_{int(separate)}.npz'
            model = net.Shared().eval()
            with np.load(inputs.checked(folder/key,receipt['files'][key])) as f:
                model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
            models.append((model,separate))
    return models


def forecast(models,x,y,q):
    regression = local.prepare(local.design(x,q),y,'full')
    _,beta,gamma,_ = local.optimize(regression,'full')
    gp = local.predict(regression,beta,gamma)
    visible = [torch.from_numpy(net.individual_features(np.vstack([r,u]))) for r,u in zip(x,q,strict=True)]
    targets = torch.tensor(np.stack([inputs.ranks(v) for v in y]),dtype=torch.float32)
    ends = np.cumsum(list(map(len,q)))
    example = torch.nn.utils.rnn.pad_sequence(visible,batch_first=True),targets.unsqueeze(2),ends
    forecasts = np.stack([net.infer(model,example,solo)[:,-1] for model,solo in models])
    estimate = np.column_stack([gp,forecasts[::2].mean(0),forecasts[1::2].mean(0)])
    return np.stack([v[:16] for v in np.split(estimate,ends[:-1])])


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_reliability_plan.md',PLAN)
    return net.program(root)


def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    models = networks(root.parent/'2026-12-19-systems-cd4-shared')
    files = {}
    started = time.monotonic()
    for site in inputs.SITES:
        x,y,q,*_ = inputs.cohort(site)
        order = partition(len(y))
        pred = np.stack([forecast(models,*mask(x,y,q,order,k)) for k in range(8)],axis=1)
        gram = moments(pred,np.take_along_axis(y,order,axis=1).reshape(len(y),8,16))
        lab,person,joint,solo = weights(gram)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,order=order,pred=pred,gram=gram,lab=lab,person=person,joint=joint,solo=solo)
        files[path.name] = inputs.sha(path)
        print(site,lab,round(time.monotonic()-started,2),flush=True)
    check(lock==program(root),'Source changed')
    print(inputs.write(root/'issued.json',dict(study=919,lock=lock,plan=PLAN,files=files,net=ISSUE)))


if __name__=='__main__':
    issue(Path(sys.argv[1]))
