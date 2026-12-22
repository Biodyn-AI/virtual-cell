"""Study 335. One shared motion representation with local split-time offsets."""
from dataclasses import dataclass
import math
import time
import numpy as np
import torch
from torch import nn

NAMES=['pooled_shared','local_identical','pooled_flat','pooled_recent',
       'blend_local','blend_flat','blend_recent','pooled_boost','local_boost',
       'blend_boost','pilot_age_birth','shared_motion']
POOLED=['pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
        'pooled_boost','blend_boost']


@dataclass
class Panel:
    site: str
    x: np.ndarray         # pilot followed by query, final column is the domain bit
    cell: np.ndarray      # age and birth strata, same order as x
    y: np.ndarray         # pilot only
    h: np.ndarray         # prior 329 query predictions
    m: int
    rate: float
    key: np.ndarray
    field: np.ndarray
    hour: np.ndarray

    @property
    def n(self):
        return len(self.y)


def clocks(period,pilot,query):
    start,end={'history':(48,72),'clock':(72,92)}[period]
    if pilot.max()+2!=start or query.min()!=start or query.max()+2>end:
        raise ValueError('Observation or pilot follow-up outside its window')


def classes(lag,site):
    width=1 if site=='Granada' else 2
    if lag.dtype.kind not in 'iu' or lag.min()<-1 or lag.max()>4*width:
        raise ValueError('Unexpected label in pilot')
    return np.where(lag<0,5,(lag.astype(np.int64)+width-1)//width)


def strata(age,birth):
    if not np.isin(birth,[0.,1.]).all() or age.min()<2:
        raise ValueError('Invalid age or birth indicator')
    return (np.minimum(8,age//4)+9*birth).astype(np.int64)


def log_prior(y,cell,*,flat=False):
    base=np.bincount(y,minlength=6)+1.
    base/=base.sum()
    # Only pilot decisions contribute. Unobserved bins inherit pilot frequencies.
    counts=np.bincount(cell[:len(y)]*6+y,minlength=108).reshape(18,6)
    if flat:
        counts.fill(0)
    return np.log((counts+256*base)/(counts.sum(1,keepdims=True)+256)).astype('f')


def standardize(x,n):
    """Two passes over pilot rows. Avoid allocating a complete duplicate matrix."""
    center=x[:n].mean(0,dtype=np.float64)
    ss=np.zeros(x.shape[1])
    for start in range(0,n,16384):
        part=x[start:min(n,start+16384)]-center
        ss+=np.einsum('ij,ij->j',part,part)
    scale=np.sqrt(ss/n).clip(1.e-6)
    for start in range(0,len(x),16384):
        block=x[start:start+16384]
        block[:]=np.clip((block-center)/scale,-5.,5.)


def quota(sizes):
    if len(sizes)==1:
        return [1024]
    mass=np.power(sizes,.75)
    first=max(1,min(1023,round(1024*mass[0]/mass.sum())))
    return [first,1024-first]


def blend(net,history,m,rate):
    return (.5*m*history+(.5*m+48)*net+16*rate)/(m+64)


def network(panels,arm,*,seed,steps=None):
    if arm not in ('shared','flat','recent'):
        raise ValueError(arm)
    if steps is None:
        steps=min(4096,max(96,math.ceil(3*sum(s.n for s in panels)/1024)))
    batch=quota([s.n for s in panels])
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(panels[0].x.shape[1],64),nn.SiLU(),nn.Dropout(.1),
                      nn.Linear(64,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,6))
    nn.init.zeros_(net[-1].bias)
    nn.init.zeros_(net[-1].weight)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
    x=[torch.from_numpy(s.x) for s in panels]
    target=[torch.from_numpy(s.y) for s in panels]
    offsets=[]
    for s in panels:
        prior=log_prior(s.y,s.cell,flat=arm=='flat')
        offsets.append(torch.from_numpy(prior[s.cell]))

    def logits(z,offset):
        if arm=='recent':
            # Leave the final domain bit untouched. Never change panel inputs.
            z=z.clone()
            z[:,-34:-1]=0.
        return net(z)+offset

    out=[np.zeros(len(s.h)) for s in panels]
    for step in range(1,steps+1):
        ids=[torch.randint(s.n,(count,)) for s,count in zip(panels,batch,strict=True)]
        def gather(values):
            return torch.cat([v[k] for v,k in zip(values,ids,strict=True)])
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(logits(gather(x),gather(offsets)),gather(target))
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (3*steps//4,steps):
            net.eval()
            with torch.inference_mode():
                for j,s in enumerate(panels):
                    for left in range(s.n,len(s.x),8192):
                        right=left+8192
                        p=logits(x[j][left:right],offsets[j][left:right]).softmax(1)
                        out[j][left-s.n:right-s.n]+=.5*p.double()[:,1:5].sum(1).numpy()
            net.train()
    return out


def tree(panels):
    from xgboost import XGBClassifier
    model=XGBClassifier(max_depth=7,learning_rate=.075,n_estimators=110,min_child_weight=5,
            reg_lambda=4.,subsample=.85,colsample_bytree=.85,n_jobs=1,random_state=335,tree_method='hist')
    ids=[np.sort(np.random.default_rng(335).choice(s.n,size=min(s.n,180000),replace=False))
         for s in panels]
    x=np.vstack([s.x[i] for s,i in zip(panels,ids,strict=True)])
    y=np.concatenate([s.y[i] for s,i in zip(panels,ids,strict=True)])
    model.fit(x,((y>0)&(y<5)).astype(int))
    return [model.predict_proba(s.x[s.n:])[:,1].astype(float) for s in panels]


def components(panels,*,steps=None,seeds=(33501,33502),secondary=False):
    """One joint fit supplies both primary sites. Secondary only returns Clemson 10×."""
    if [p.site for p in panels]!=['Clemson10' if secondary else 'Clemson20','Granada']:
        raise ValueError('Only one Clemson magnification and Granada per fit')
    start=time.monotonic()
    def average(group,arm):
        runs=[network(group,arm,steps=steps,seed=seed) for seed in seeds]
        print([s.site for s in group],arm,round(time.monotonic()-start,1),flush=True)
        return [np.mean(r,axis=0) for r in zip(*runs,strict=True)]
    shared,flat,recent=[average(panels,arm) for arm in ('shared','flat','recent')]
    boosted=tree(panels)
    outputs=[]
    for i,s in enumerate(panels[:1] if secondary else panels):
        local=average([s],'shared')[0]
        prior=np.exp(log_prior(s.y,s.cell).astype(float))[s.cell[s.n:],1:5].sum(1)
        def combine(p):
            return blend(p,s.h,s.m,s.rate)
        columns=[shared[i],local,flat[i],recent[i],combine(local),combine(flat[i]),
                 combine(recent[i]),boosted[i],tree([s])[0],combine(boosted[i]),prior,
                 combine(shared[i])]
        probs=np.column_stack(columns)
        assert probs.shape==(len(s.hour),len(NAMES)) and ((0<=probs)&(probs<=1)).all()
        outputs.append(probs)
    return outputs
