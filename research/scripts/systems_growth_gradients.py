"""1012. Estimate nine historical growth levels and their twelve changes jointly."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_absence_score as prior

base,grid,identity = prior.base,prior.src.grid,prior.src.identity
PARENT = '87560e5d6fac7c8056eb5f246617d58dc1af303a76d9d595c4d6660b1631d3bb'
PLAN = '210bd3ccdf6361ebf5dfb97d96b5bb79d83e6fb9bd4af2848932b7a1e45a6820'
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-gradients'
MODES = ['uncoupled','center','reverse','no_donors','no_votes','no_steps','full']
NAMES = [k+'1012' for k in ['node','flat',*MODES[:5],'tree','no_steps','gradients']]
START = [0,1,3,4,6,7,0,1,2,3,4,5]
END = [1,2,4,5,7,8,3,4,5,6,7,8]
D = np.eye(9)[END]-np.eye(9)[START]
SOLVE = np.linalg.inv(np.eye(9)+D.T@D)
DIFF,HAT = [torch.as_tensor(z,dtype=torch.float32) for z in (D,SOLVE)]


def reconstruct(u,e):
    return (u+e@D)@SOLVE


def summaries(group,line,query,y,dep):
    """Aggregate to one vote per donor line before computing any quantile."""
    tab = pd.DataFrame(np.column_stack([y,dep])).groupby([group,line]).median()
    by = tab.groupby(level=0)
    count = by.size().reindex(query,fill_value=0).to_numpy()
    med = by.median().reindex(query).to_numpy()
    q = [by.quantile(k).reindex(query).to_numpy()[:,9:] for k in (.25,.75)]
    local = np.stack([med[:,:9],med[:,9:],*q],-1)
    change = tab.to_numpy().reshape(-1,2,9)@D.T
    steps = pd.DataFrame(change.reshape(-1,24),index=tab.index).groupby(level=0).median()
    edges = steps.reindex(query).to_numpy().reshape(-1,2,12).transpose(0,2,1)
    local[count<3],edges[count<3] = 0.,0.
    return count,local,edges


def positions(s,donors,local,edges):
    a,b = np.broadcast_arrays(s[:,0,:,None],s[:,1,None,:])
    expected = grid.independent(s).reshape(-1,9)
    offset = expected-expected[:,[4]]
    left,right = a.reshape(-1,9),b.reshape(-1,9)
    growth = np.stack([left,right,np.minimum(left,right),expected],2)
    terms = np.stack(np.broadcast_arrays(offset/25.,np.repeat([-1.,0.,1.],3),
                     np.tile([-1.,0.,1.],3),np.log1p(donors[:,None])/4.),-1)
    terms[:,:,0] = np.arcsinh(terms[:,:,0])
    local[:,:,0] = 100.-local[:,:,0]
    local[donors<3] = 0.
    z = np.concatenate([np.arcsinh((100.-growth)/25.),terms,np.arcsinh(local/25.)],-1)
    return z,np.arcsinh(edges/25.),offset


def scale(x,m):
    low,mid,high = np.quantile(x[:m],[.25,.5,.75],axis=0)
    return np.arcsinh((x-mid)/(high-low).clip(min=1.))


def inputs(banks):
    ids,p,y,w,s,count = prior.src.prior.src.training(banks)
    global_x,local_x,steps,reference,targets = [],[],[],[],[]
    start = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            rows,raw,labels,x,_,_ = grid.source.data(site,phase)
            n = len(labels)
            sl = slice(start,start+len(x))
            start += len(x)
            flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
            singles = np.where(flip[:,None,None],raw[:,::-1,:3],raw[:,:,:3])
            np.testing.assert_array_equal(singles[n:].reshape(-1,6),s[sl])
            np.testing.assert_array_equal(x[:,84:86],p[sl,:2])
            with np.load(grid.archived(site,'history')) as f:
                growth = grid.select(rows.iloc[:n],f,labels)
                if phase=='development':
                    goal = grid.select(rows.iloc[n:],f,y[sl])
                    targets.append(np.where(flip[n:,None,None],goal.transpose(0,2,1),goal).reshape(-1,9))
            curve = np.where(flip[:n,None,None],growth.transpose(0,2,1),growth).reshape(-1,9)
            departure = curve-grid.independent(singles[:n]).reshape(-1,9)
            group,line = grid.codes(rows)
            donors,local,edges = summaries(group[:n],line[:n],group[n:],curve,departure)
            np.testing.assert_array_equal(donors,count[sl])
            node,edge,offset = positions(singles[n:],donors,local,edges)
            global_x.append(np.column_stack([x,p[sl,2:]-p[sl,:1]]))
            local_x.append(node)
            steps.append(edge)
            reference.append(p[sl,:1]+offset)
            print(site,phase,len(x),int((donors>=3).sum()),flush=True)
    assert start==len(p)
    ref = np.vstack(reference)
    z = (np.vstack(targets)-ref[:len(y)])/10.
    arrays = scale(np.vstack(global_x),len(y)),np.vstack(local_x),np.vstack(steps)
    assert all(np.isfinite(a).all() for a in (*arrays,z))
    return ids,tuple(a.astype(np.float32) for a in arrays),z,w,ref,count,s[:,1::3].max(1)


def mask(g,n,e,mode):
    if mode=='no_votes':
        g = g.copy()
        g[:,88:] = 0.
    if mode in ('no_donors','reverse'):
        n = n.copy()
        if mode=='no_donors':
            n[:,:,7:] = 0.
            e = np.zeros_like(e)
        else:
            n[:,:,8:] = n[:,::-1,8:].copy()
            e = -e.reshape(-1,2,6,2)[:,:,::-1].reshape(-1,12,2)
    return g,n,e


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_x = nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.local = nn.Linear(12,32)
        self.hidden = nn.Sequential(nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.level = nn.Linear(32,1)
        self.change = nn.Sequential(nn.Linear(66,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,g,n,e):
        h = self.hidden(self.global_x(g)[:,None]+self.local(n))
        edges = torch.cat([h[:,START],h[:,END],e],2)
        return self.level(h)[:,:,0],self.change(edges)[:,:,0]


def objective(u,e,target,mode):
    def loss(a,b):
        return nn.functional.smooth_l1_loss(a,b,beta=.1)
    f = u if mode=='uncoupled' else (u+e@DIFF)@HAT
    center = loss(f[:,4],target[:,4])
    if mode=='center':
        return center
    other = 4*center+2*loss(f,target)+loss(u,target)
    return other/7 if mode=='no_steps' else (other+loss(e,target@DIFF.T))/8


def fit(root,mode,seed,inputs,z,w):
    torch.manual_seed(seed)
    m = len(z)
    model = Surface()
    evaluator = Surface().double()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,1200,eta_min=.00005)
    x = [torch.from_numpy(a) for a in inputs]
    target = torch.tensor(z,dtype=torch.float32)
    batches = np.random.default_rng(seed).choice(m,size=(1200,256),p=w)
    issued,trace = [],[]
    for step,ix in enumerate(batches,1):
        loss = objective(*model(*(a[ix] for a in x)),target[ix],mode)
        trace.append(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (900,1050,1200):
            with torch.no_grad():
                evaluator.load_state_dict(model.state_dict())
                raw = [torch.cat(evaluator(*(a[i:i+512].double() for a in x)),1).numpy()
                       for i in range(m,len(x[0]),512)]
                issued.append(np.vstack(raw))
                state = {k:v.numpy() for k,v in model.state_dict().items()}
                np.savez(root/f'{mode}_{seed}_{step}.npz',**state)
    return np.stack(issued),trace


def tree(root,x,z,w):
    design = np.column_stack([a.reshape(len(a),-1) for a in x])
    model = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
        max_iter=140,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,
        early_stopping=False,random_state=10122)
    model.fit(design[:len(z)],z[:,4],sample_weight=len(w)*w)
    np.savez(root/'trees.npz',initial=model._baseline_prediction,
             **{str(i):row[0].nodes for i,row in enumerate(model._predictors)})
    return model.predict(design[len(z):])


def issue():
    torch.set_num_threads(1)
    root = OUT/'issued'
    assert __debug__ and base.digest(Path('docs/systems_growth_gradients_plan.md'))==PLAN
    banks = prior.load(PARENT)
    ids,x,z,w,ref,n,high = inputs(banks)
    root.mkdir()
    np.savez(root/'training.npz',ids=ids,g=x[0],local=x[1],edges=x[2],z=z,w=w,reference=ref)
    center = ref[len(z):,4]
    models = dict(tree=tree(root,x,z,w))
    for mode in MODES:
        inputs_mode = mask(*x,mode)
        votes,trace = zip(*(fit(root,mode,seed,inputs_mode,z,w) for seed in (10120,10121)))
        np.savez(root/(mode+'.npz'),votes=votes,trace=trace)
        fitted = np.mean(votes,axis=(0,1))
        u,e = fitted[:,:9],fitted[:,9:]
        surface = u if mode=='uncoupled' else reconstruct(u,e)
        if mode=='full':
            models['node'] = u[:,4]
            models['flat'] = reconstruct(u,0.*e)[:,4]
        models[mode] = surface[:,4]
        print(mode,np.mean(abs(surface[:,4])),flush=True)
    ordered = ['node','flat',*MODES[:5],'tree','no_steps','full']
    output = center[:,None]+10.*np.column_stack([models[k] for k in ordered])
    surface = ref[len(z):]+10.*surface
    assert np.isfinite(output).all() and output.shape==(15147,10)
    np.testing.assert_array_equal(surface[:,4],output[:,-1])
    duplicate = {}
    i = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        j = i+len(rows)
        values = output[i:j]
        duplicate[site] = identity(np.column_stack([pred,values]))
        np.savez(root/(site+'.npz'),ids=rows.center.to_numpy(),names=NAMES,values=values,
                 surface=surface[i:j],donors=n[len(z)+i:len(z)+j],high=high[len(z)+i:len(z)+j])
        i = j
    files = {f.name:base.digest(f) for f in sorted(root.glob('*.npz'))}
    record = dict(study=1012,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,duplicate=duplicate,numpy=np.__version__,torch=torch.__version__)
    path = root/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()
