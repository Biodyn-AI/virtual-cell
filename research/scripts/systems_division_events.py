"""890. Pilot-only competing events with age and lineage at observed landmarks."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from scipy.special import expit,logit
from scipy.stats import rankdata
import torch
from torch import nn
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as prev
from scripts.repeat_live_trajectory import summarize

HOME=b.BASE/"2026-12-19-systems-division-events"
HISTORY=b.BASE/"2026-12-17-division-trajectory-inputs"
SEQUENCE="0e6eb6b822eba9ea14fdd9ba3bf647f2846b5fa29b7dd767c87a69d4a277ba15"
PRIOR="7877619645303a61fa310b390ad33ec843e5d7ae0feead9b2541c62d23d6b228"
NAMES=("event_raw","event_raw_short","event_raw_no_lineage","event_short","event_no_lineage","event_survival")
require=b.require


def freeze(pin):
    require(__debug__,"Use Python checks")
    for rel,sha in b.manifest(HOME/"frozen.sha256",pin).items():
        stored=b.checked(HOME/rel,sha)
        folder="tests" if stored.name.startswith("test_") else ("docs" if stored.suffix==".md" else "scripts")
        b.checked(Path(folder)/stored.name,sha)
    b.checked(prev.HOME/"SHA256SUMS",PRIOR)
    b.checked(prev.PROJECTION,prev.PROJECT)


def previous(name):
    sha=b.manifest(prev.HOME/"SHA256SUMS",PRIOR)[name]
    return b.load(b.checked(prev.HOME/name,sha))


def successor(obs,edges,rate,keys,hour,lag):
    """Advance only completed pilot negatives along strictly one-to-one chains."""
    require(rate in (2,4) and max(hour)<=46 and min(hour)>=2,"Pilot horizon")
    t={row[1]:row[0] for row in obs if row[0]<=46*rate}
    links=set()
    for u,v in edges:
        if u not in t or v not in t:
            continue
        if t[u]>t[v]:
            u,v=v,u
        if t[v]==t[u]+1:
            links.add((u,v))
    from collections import Counter
    outgoing=Counter(u for u,v in links)
    incoming=Counter(v for u,v in links)
    unique={u:v for u,v in links if outgoing[u]==incoming[v]==1}
    where={k:i for i,k in enumerate(keys)}
    require(len(where)==len(keys),"Key collision")
    after=np.full(len(keys),-1)
    for i,k in enumerate(keys):
        require(t[k]==hour[i]*rate,"Spot time")
        if lag[i] or hour[i]==46:
            continue
        for _ in range(2*rate):
            require(k in unique,"Expected continuous pilot follow-up")
            k=unique[k]
        require(k in where and hour[where[k]]==hour[i]+2,"Missing eligible landmark")
        after[i]=where[k]
    return after


def targets(lag,rate,links):
    """-1 means unobserved, 0 continued, 1 interrupted, 2–5 split time."""
    require(np.all((links==-1)|((links>=0)&(links<len(lag))&(lag==0))),"Invalid continuation")
    status=b.states(lag,rate,"renewal")
    result=np.full((len(lag),4),-1,dtype=np.int64)
    cursor=np.arange(len(lag))
    for j in range(4):
        alive=cursor>=0
        result[alive,j]=status[cursor[alive]]
        cursor[alive]=links[cursor[alive]]
    return result


def inputs(site):
    rate=2 if site=="Granada" else 4
    source=json.loads(b.previous("inputs.json").read_text())["panels"]["history_"+site]["inputs"]
    paths={Path(k).name:b.checked(b.BASE/k,v) for k,v in source.items()}
    pilot=b.load(paths["pilot.npz"])
    require(set(pilot)=={"field","key","x","lag"} and pilot["x"][:,0].max()==46,"Pilot schema")
    take=np.flatnonzero(pilot["x"][:,0]%2==0)
    n=len(pilot["x"])
    x,field,keys,lag=(pilot[k][take] for k in ("x","field","key","lag"))
    del pilot
    if rate==2:
        groups=prev.granada(paths["transient.json"])
    else:
        groups=((k,*prev.clemson(paths[f"mdamb_FLD_{k}.xml"])) for k in np.unique(field))
    links=np.full(len(x),-1)
    seen=set()
    for v,obs,edges in groups:
        rows=np.flatnonzero(field==v)
        require(len(rows) and v not in seen,"Recording roster")
        part=successor(obs,edges,rate,keys[rows],x[rows,0],lag[rows])
        valid=part>=0
        links[rows[valid]]=rows[part[valid]]
        seen.add(v)
    require(seen==set(field),"Missing pilot recording")
    valid=links>=0
    np.testing.assert_array_equal(valid,(lag==0)&(x[:,0]<46))
    np.testing.assert_array_equal(x[valid,1]+2,x[links[valid],1])
    np.testing.assert_array_equal(x[valid,2:5],x[links[valid],2:5])
    y=targets(lag,rate,links)
    for j in range(4):
        require(np.all(x[y[:,j]>=0,0]+2*(j+1)<=48),"Follow-up after pilot cutoff")
    query=b.load(paths["query.npz"])
    require(set(query)=={"field","key","x"} and set(query["x"][:,0])==set(range(48,72,2)),"Query schema")
    require((len(query["field"]),len(np.unique(query["field"])))==b.SITES[site],"Query size")
    x=np.r_[x,query["x"]]
    field=np.r_[field,query["field"]]
    keys=np.r_[keys,query["key"]]
    item="history_"+site+".npz"
    sha=b.manifest(HISTORY/"SHA256SUMS",SEQUENCE)[item]
    selected=np.r_[take,np.arange(n,n+len(query["field"]))]
    with np.load(b.checked(HISTORY/item,sha),allow_pickle=False) as archive:
        require(int(archive["train_n"])==n,"History pilot size")
        for k,r in (("hour",x[:,0]),("key",keys),("field",field)):
            np.testing.assert_array_equal(archive[k][selected],r)
        seq,mask=archive["seq"][selected],archive["mask"][selected]
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],rtol=2.e-6,atol=2.e-6)
    track=summarize(seq,mask)
    proof=previous(f"issued/{site}.npz")
    for k,r in (("hour",query["x"][:,0]),("key",query["key"]),("field",query["field"])):
        np.testing.assert_array_equal(proof[k],r)
    np.testing.assert_array_equal(proof["names"],prev.NAMES)
    return x,field,keys,y,track,proof["pred"][:,0]


def projection(x):
    """Only deterministic aging conditional on continued tracking, no future covariates."""
    lead=1+2*np.arange(4,dtype=np.float32)[None,:]
    age=x[:,1:2]+lead
    since=x[:,7:8]+lead
    return np.stack([np.broadcast_to(lead/8,age.shape),age/(age+12),
        x[:,3:4]*np.tanh((age-x[:,4:5])/8),x[:,6:7]*np.exp(-since/2),
        x[:,2:3]*np.tanh((age-16)/8),x[:,5:6]*np.exp(-lead/4)],axis=2).astype(np.float32)


def features(x,field,track,n,mask_lineage=False):
    """Transform each cell independently of observations in other query images."""
    x=x.copy()
    if mask_lineage:
        x[:,1:8]=0
    columns=x[:,[1,11,12,13,14,15,16,19,20,23,24]]
    relative=np.empty_like(columns)
    order=np.lexsort((x[:,0],field))
    boundary=(np.diff(x[order,0])!=0)|(np.diff(field[order])!=0)
    for rows in np.split(order,np.flatnonzero(boundary)+1):
        relative[rows]=(rankdata(columns[rows],axis=0)-.5)/len(rows)
    design=np.column_stack([x[:,1:],track,relative]).astype(np.float32)
    center=design[:n].mean(0,dtype=np.float64)
    scale=design[:n].std(0,dtype=np.float64).clip(1.e-6)
    design-=center
    design/=scale
    require(np.isfinite(design).all(),"Nonfinite predictor")
    return design.clip(-5,5)


class Risk(nn.Module):
    def __init__(self,width,bias):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,48))
        self.clock=nn.Linear(6,48)
        self.out=nn.Linear(48,6)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("prior",torch.tensor(bias,dtype=torch.float32))

    def forward(self,x,t):
        latent=torch.nn.functional.silu(self.state(x)[:,None,:]+self.clock(t))
        return self.out(latent)+self.prior[:t.shape[1]]


def masked(logits,states):
    return nn.functional.cross_entropy(logits.reshape(-1,6),states.reshape(-1),ignore_index=-1)


def train(x,lead,y,seed,steps):
    torch.manual_seed(seed)
    n=len(y)
    m=y.shape[1]
    obs=torch.from_numpy(y)
    times=torch.from_numpy(lead)
    latent=torch.from_numpy(x)
    counts=np.stack([np.bincount(col[col>=0],minlength=6)+1 for col in y.T])
    net=Risk(x.shape[1],np.log(counts/counts.sum(1,keepdims=True)))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00015)
    snapshots=[]
    for step in range(1,steps+1):
        idx=torch.randint(n,(1024,))
        optimizer.zero_grad(set_to_none=True)
        loss=masked(net(latent[idx],times[idx,:m]),obs[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        scheduler.step()
        if step in {steps*3//4,steps}:
            net.eval()
            with torch.no_grad():
                blocks=[]
                for start in range(n,len(x),8192):
                    take=slice(start,start+8192)
                    blocks.append(net(latent[take],times[take,:1])[:,0].softmax(1).numpy())
                snapshots.append(np.vstack(blocks))
            net.train()
    return np.mean(snapshots,axis=0,dtype=np.float64)


def pool(p,q):
    return expit((logit(p.clip(1.e-5,1-1.e-5))+logit(q.clip(1.e-5,1-1.e-5)))/2)


def forecast(x,field,y,track,base):
    n=len(y)
    steps=min(1152,max(192,int(np.ceil(4*n/1024))))
    events=int((y[:,0]>=2).sum())
    raw=[]
    details=[]
    design=features(x,field,track,n)
    lead=projection(x)
    for arm in ("full","short","no_lineage"):
        target=y[:,:1] if arm=="short" else y
        if arm=="no_lineage":
            design=features(x,field,track,n,True)
            lead[:,:,1:]=0
        estimates=np.mean([train(design,lead,target,seed,steps) for seed in (89001,89002)],axis=0)
        np.testing.assert_allclose(estimates.sum(1),1.,atol=1.e-6)
        details.append(estimates)
        score=estimates[:,2:].sum(1)
        raw.append((events*score+16*(events/n))/(events+16))
        print("Trained",arm,steps,"updates per seed",flush=True)
    return np.column_stack([*raw,pool(raw[1],base),pool(raw[2],base),pool(raw[0],base)]),np.stack(details)


def issue(pin):
    freeze(pin)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=HOME/"issued"
    folder.mkdir()
    details={}
    for site in b.SITES:
        print("Reconstruct pilot",site,flush=True)
        x,field,key,y,track,base=inputs(site)
        n=len(y)
        print("Fit",site,n,"peak",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        p,heads=forecast(x,field,y,track,base)
        require(np.isfinite(p).all() and p.min()>=0 and p.max()<=1,"Invalid probability")
        file=folder/(site+".npz")
        np.savez(file,field=field[n:],hour=x[n:,0],key=key[n:],birth=x[n:,2],pred=p,names=NAMES,
                 base=base,heads=heads)
        details[site]=dict(file=b.digest(file),pilot=n,windows=(y>=0).sum(0).tolist(),
            events=(y>=2).sum(0).tolist(),losses=(y==1).sum(0).tolist(),query=len(p),
            peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print("Issued",site,details[site],flush=True)
        del x,field,key,y,track,p,heads,base
    freeze(pin)
    receipt=folder/"issued.json"
    with receipt.open("x") as stream:
        print(json.dumps(dict(study=890,lock=pin,source=PRIOR,sites=details),indent=2),file=stream)
    print("Release",b.digest(receipt),flush=True)


if __name__=="__main__":
    issue(*sys.argv[1:])
