"""1033. Learn to condition on the complete dose response of other cell lines."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_bridge_score as prior
from scripts.systems_growth_signal import training

base,grid,identity = prior.base,prior.src.grid,prior.src.identity
PARENT = '918d71a15832a68a8bd60505217f0c7eece65073045aa405f16ac2fa015971d2'
PLAN = 'a3b0e273b3efddd18782a8bf6ec4500cdc3237ecc57d292119d26e4db2b38c52'
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-conditional'
CONDITIONS = ('nopair','center','displaced','isotropic','full')
MODES = (*CONDITIONS[:-1],'static','ridge','tree','quadratic','linked','full')
NAMES = [k+'1033' for k in MODES[:-1]]+['conditional1033']
POSITION = [1/16]*4+[1/2]+[1/16]*4
TRANSPOSE = np.arange(9).reshape(3,3).T.ravel()
SEEDS = (10330,10331)


def prepare(rows,raw,growth):
    """One historical entry per aligned pair, middle doses and line."""
    n = len(growth)
    g,line = grid.codes(rows)
    swap = (rows['first'].astype(str)>rows.second.astype(str)).to_numpy()
    singles = np.where(swap[:,None,None],raw[:,::-1,:3],raw[:,:,:3]).reshape(-1,6)
    history = np.where(swap[:n,None,None],growth.swapaxes(1,2),growth)
    table = pd.DataFrame(np.column_stack([singles[:n],history.reshape(-1,9)]))
    collapsed = table.groupby([g[:n],line[:n]]).median()
    address = collapsed.index.get_level_values(0).to_numpy()
    count = np.bincount(address,minlength=g.max()+1)
    assert count.max()<=60 and np.isfinite(collapsed.values).all()
    slot = np.arange(len(address))-(count.cumsum()-count)[address]
    index = np.full((len(count),60),-1)
    index[address,slot] = np.arange(len(address))
    assert not set(zip(g[:n],line[:n])).intersection(zip(g[n:],line[n:]))
    return collapsed.to_numpy(),index,singles[n:],g[n:]


def episodes(rng,index,size):
    """First random line is hidden. Sample only from the others."""
    valid = np.flatnonzero(index[:,0]>=0)
    rows = index[rng.choice(valid,size)]
    priority = np.where(rows>=0,rng.random(rows.shape),2.)
    order = np.take_along_axis(rows,np.argsort(priority,axis=1),axis=1)
    cap = rng.choice([0,4,12,24,60],size)
    support = np.where(np.arange(59)<cap[:,None],order[:,1:],-1)
    return order[:,0],support,rng.random(size)<.5


def encoder():
    return nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,54))


def posterior(params,residual,available,mode):
    """Solve the four-dimensional ridge system independently for each set."""
    mu,precision = params[...,0],.2+1.8*torch.sigmoid(params[...,1])
    v = torch.tanh(params[...,2:])
    if mode=='isotropic':
        precision = torch.ones_like(precision)
    positions = params.new_tensor(POSITION)
    if mode=='center':
        positions[torch.arange(9)!=4] = 0.
    if mode=='nopair':
        positions.zero_()
    mass = available[:,:,None]*precision*positions
    weighted = (mass[:,:,:,None]*v).flatten(1,2).transpose(1,2)
    gram = weighted@v.flatten(1,2)+torch.eye(4,dtype=params.dtype)
    rhs = weighted@(residual-mu).clamp(-3.,3.).reshape(len(v),-1,1)
    cov = torch.linalg.inv(gram)
    return (cov@rhs).squeeze(-1),cov


def coordinates(rows):
    x = rows[:,:6].reshape(-1,2,3)
    return np.arcsinh((100.-rows[:,:6])/25.),grid.independent(x).reshape(-1,9)


def schedule(net,steps,rate):
    opt = torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.01)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)


def update(objective,net,opt,step):
    opt.zero_grad()
    objective.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    step.step()


def train_encoder(donor,index,seed,steps=1500):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = encoder()
    opt,step = schedule(net,steps,.002)
    x,expected = coordinates(donor)
    y = (donor[:,6:]-expected)/20.
    # Row -1 contains no historical measurements, including in the reversed view.
    def views(a,b):
        return torch.tensor(np.stack([np.vstack([v,np.zeros((1,v.shape[1]))]) for v in (a,b)]),
                            dtype=torch.float32)
    singles = views(x,np.roll(x,3,axis=1))
    response = views(y,y[:,TRANSPOSE])
    weights = torch.tensor(POSITION)
    for _ in range(steps):
        q,ids,reverse = episodes(rng,index,64)
        orientation = reverse.astype(int)
        h = net(singles[orientation[:,None],ids]).reshape(64,-1,9,6)
        z,_ = posterior(h,response[orientation[:,None],ids],torch.tensor(ids>=0),'full')
        params = net(singles[orientation,q]).reshape(64,9,6)
        pred = params[:,:,0]+(torch.tanh(params[:,:,2:])*z[:,None]).sum(2)
        loss = nn.functional.smooth_l1_loss(pred,response[orientation,q],beta=.15,reduction='none')
        update((loss@weights).mean(),net,opt,step)
    return net.double()


@torch.no_grad()
def infer(net,donor,index,query,group):
    """Aggregate once per historical group and then condition each query separately."""
    x,ref = coordinates(donor)
    q,expected = coordinates(query)
    slots = (index>=0).sum(1)
    previous = index[np.arange(len(index))[:,None],(np.arange(60)-1)%np.maximum(1,slots)[:,None]]
    out = {k:np.zeros((len(q),27)) for k in CONDITIONS}
    for flip in (False,True):
        orient = TRANSPOSE if flip else np.arange(9)
        def params(a):
            k = np.roll(a,3,axis=1) if flip else a
            return net(torch.tensor(k)).reshape(-1,9,6)
        support = params(x)
        target = params(q)
        growth = donor[:,6:]
        for mode in CONDITIONS:
            zs,cs = [],[]
            for i in range(0,len(index),128):
                ids = index[i:i+128]
                other = previous[i:i+128] if mode=='displaced' else ids
                residual = (growth[other]-ref[ids])/20.
                z,cov = posterior(support[ids],torch.tensor(residual[:,:,orient]),
                                  torch.tensor(ids>=0),mode)
                zs.append(z)
                cs.append(cov)
            mu = target[:,orient,0]
            v = torch.tanh(target[:,orient,2:])
            change = (v*torch.cat(zs)[group,None]).sum(2)
            spread = ((v@torch.cat(cs)[group])*v).sum(2)
            out[mode] += .5*np.column_stack([expected+20.*mu.numpy(),expected+20.*(mu+change).numpy(),spread.numpy()])
    return out


def scaled(x,n):
    lo,mid,hi = np.quantile(x[:n],[.25,.5,.75],axis=0)
    return np.arcsinh((x-mid)/np.maximum(1.,hi-lo))


def readout(x,y,w,seed,quadratic):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(x.shape[1],96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                        nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
    opt,step = schedule(net,1200,.0015)
    features = torch.tensor(x[:len(y)],dtype=torch.float32)
    target = torch.tensor(y,dtype=torch.float32)
    models = []
    for i in range(1,1201):
        ids = rng.choice(len(w),512,p=w)
        pred = net(features[ids])[:,0]
        loss = ((pred-target[ids])**2).mean() if quadratic else nn.functional.smooth_l1_loss(
                    pred,target[ids],beta=.1)
        update(loss,net,opt,step)
        if i in (900,1050,1200):
            models.append({key:v.detach().numpy().copy() for key,v in net.state_dict().items()})
    net.double()
    with torch.no_grad():
        values = []
        for state in models:
            net.load_state_dict({k:torch.tensor(v) for k,v in state.items()})
            values.append(net(torch.tensor(x[len(y):]))[:,0].numpy())
    return np.mean(values,axis=0),models


def calibrate(x,y,w,p,count,panels,root):
    n = len(y)
    np.testing.assert_array_equal(x[:,84:86],p[:,:2])
    prior_x = np.column_stack([x,p[:,2:]-x[:,[84]]])
    estimates,params = [],{}
    for mode in MODES:
        f = panels[mode if mode in panels else 'full']
        extra = np.column_stack([f[:,:18]-x[:,[84]],f[:,18:],np.log1p(count)])
        if mode=='static':
            extra.fill(0.)
        features = scaled(np.column_stack([prior_x,extra]),n)
        start = p[:,4:7].mean(1) if mode=='linked' else x[:,84]
        target = (y-start[:n])/10.
        if mode=='ridge':
            a = np.column_stack([np.ones(len(features)),features])
            v = a[:n].T*w
            penalty = .01*np.diag(np.arange(a.shape[1])!=0)
            params['ridge'] = np.linalg.solve(v@a[:n]+penalty,v@target)
            answer = a[n:]@params['ridge']
        elif mode=='tree':
            tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                   max_iter=140,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,
                   early_stopping=False,random_state=10334)
            tree.fit(features[:n],target,sample_weight=n*w)
            answer = tree.predict(features[n:])
            np.savez(root/'tree.npz',initial=tree._baseline_prediction,
                     **{str(i):branch[0].nodes for i,branch in enumerate(tree._predictors)})
        else:
            answers = []
            for seed in (10332,10333):
                value,models = readout(features,target,w,seed,mode=='quadratic')
                answers.append(value)
                for j,state in enumerate(models):
                    params.update({f'{mode}_{seed}_{j}_{k}':v for k,v in state.items()})
            answer = np.mean(answers,axis=0)
        estimates.append(start[n:]+10.*answer)
        print('Calibrated',mode,flush=True)
    np.savez(root/'readouts.npz',**params)
    return np.column_stack(estimates)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_conditional_plan.md'))==PLAN
    banks = prior.load(PARENT)
    ids,p,y,w,s,count = training(banks)
    root = OUT/'issued'
    root.mkdir()
    panels,all_x = {k:[] for k in CONDITIONS},[]
    nets,initial = {},{}
    offset = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            rows,raw,values,x,_,_ = grid.source.data(site,phase)
            m = len(values)
            with np.load(grid.archived(site,'history')) as f:
                growth = grid.select(rows.iloc[:m],f,values)
            donor,index,query,group = prepare(rows,raw,growth)
            sl = slice(offset,offset+len(query))
            np.testing.assert_array_equal(query,s[sl])
            np.testing.assert_array_equal((index[group]>=0).sum(1),count[sl])
            if phase=='development':
                np.testing.assert_array_equal(rows.center.to_numpy()[m:],ids[sl])
                initial[site] = set(rows.center.iloc[:m])
                nets[site] = []
                for seed in SEEDS:
                    net = train_encoder(donor,index,seed)
                    nets[site].append(net)
                    np.savez(root/f'{site}_{seed}.npz',**{k:v.numpy() for k,v in net.state_dict().items()})
                    print('Learned',site,seed,flush=True)
            else:
                assert initial[site].issubset(set(rows.center.iloc[:m]))
                np.testing.assert_array_equal(rows.center.to_numpy()[m:],banks[site][0].center)
            results = [infer(net,donor,index,query,group) for net in nets[site]]
            block = {k:np.mean([r[k] for r in results],axis=0) for k in CONDITIONS}
            for k,f in block.items():
                assert np.isfinite(f).all()
                panels[k].append(f)
            np.savez(root/(site+'_'+phase+'.npz'),ids=rows.center.to_numpy()[m:],
                     support=rows.center.to_numpy()[:m],counts=count[sl],**block)
            print(site,phase,len(donor),len(query),flush=True)
            all_x.append(x)
            offset += len(query)
    assert offset==len(s)
    forecasts = calibrate(np.vstack(all_x),y,w,p,count,{k:np.vstack(t) for k,t in panels.items()},root)
    assert forecasts.shape==(15147,10) and np.isfinite(forecasts).all()
    duplicate = {}
    i = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        j = i+len(rows)
        values = forecasts[i:j]
        duplicate[site] = identity(np.column_stack([pred,values]))
        assert not duplicate[site]
        np.savez(root/(site+'.npz'),ids=rows.center.to_numpy(),names=NAMES,values=values,
                 donors=count[len(y)+i:len(y)+j],high=s[len(y)+i:len(y)+j,1::3].max(1))
        i = j
    files = {f.name:base.digest(f) for f in sorted(root.glob('*.npz'))}
    record = dict(study=1033,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,roster=base.ROSTER,duplicate=duplicate,numpy=np.__version__,
                  torch=torch.__version__,names=NAMES)
    path = root/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()
