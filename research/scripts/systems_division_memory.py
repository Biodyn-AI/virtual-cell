"""977. Forward predictions from recurrent histories of morphology and movement."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from torch import nn
from scripts import systems_division_renewal as b
from scripts import systems_division_transitions as steps
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-memory'
PLAN = '842c14062180d6af7a88cb3012e2399072b65dc9f808aca88698dd259ddc80e8'
EVALUATION = 'c8848cfeb31f4d867c5ae41202354c96e3040bbf65f175053063fdcabb0a8d8e'
SEEDS = (1977,2977)
MODES = ('full','recent','pooled')
CLOCKS = (24,36,48)
UPDATES = 1200


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_memory_plan.md'),PLAN)
    b.checked(Path('docs/systems_division_memory_score_plan.md'),EVALUATION)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)


def channels(seq,mask):
    """Preserve incoming adjacent changes only. Reverse into chronological order."""
    b.require(mask.shape==(len(seq),17) and mask[:,:5].all() and
              not np.any(mask[:,1:] & ~mask[:,:-1]),'Noncontiguous history')
    delta = np.diff(seq.astype(float),axis=1)*-1
    norm = np.linalg.norm(delta[:,:,2:],axis=2)
    product = norm[:,1:]*norm[:,:-1]
    dot = (delta[:,1:,2:]*delta[:,:-1,2:]).sum(-1)
    turn = np.zeros_like(norm)
    np.divide(dot,product,out=turn[:,:-1],where=(product>0)&mask[:,2:])
    relative = (seq[:,:-1,:2].astype(float)-seq[:,:1,:2])/.3
    visible = np.dstack((delta[:,:,:2]/.15,np.log1p(4*norm),turn,relative,mask[:,1:]))
    visible[~mask[:,1:]] = 0.
    return np.clip(visible[:,::-1],-4.,4.).astype(np.float32,order='C')


def transform(sequence,mode):
    if mode=='full':
        return sequence
    if mode=='pooled':
        valid = sequence[:,:,6:7]
        return valid*(sequence.sum(1,keepdim=True)/valid.sum(1,keepdim=True))
    b.require(mode=='recent','Unknown design')
    short = torch.zeros_like(sequence)
    short[:,-4:] = sequence[:,-4:]
    short[:,-4,3] = 0.  # The turn at this boundary would need an earlier point.
    return short


def labels(lag,rate):
    return b.states(lag,rate,'renewal')


def windows(clock,end):
    return np.flatnonzero(clock+2<=end),np.flatnonzero((clock>=end)&(clock<(72 if end==48 else end+12)))


def batches(groups,seed,steps):
    rng = np.random.default_rng(seed)
    size = np.sqrt(list(map(len,groups)))
    selected = rng.choice(len(groups),size=(steps,384),p=size/size.sum())
    rows = np.empty_like(selected)
    for j,ids in enumerate(groups):
        take = selected==j
        rows[take] = rng.choice(ids,size=take.sum())
    return rows


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(7,16,batch_first=True)
        self.head = nn.Sequential(nn.Linear(23,24),nn.SiLU(),nn.Linear(24,6))

    def forward(self,sequence,static):
        _,state = self.gru(sequence)
        return self.head(torch.cat((state[0],static),dim=1))


def inputs(site):
    x,f,lag,_,key = b.inputs(site)
    steps.parent.boundary(x[:,0],lag)
    name = '2026-12-14-division-live-history/'+site+'/pilot.npz'
    pin = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs'][name]
    with np.load(b.checked(b.BASE/name,pin)) as pilot:
        ix = np.flatnonzero(pilot['x'][:,0]%2==0)
        keys = np.r_[pilot['key'][ix],key]
        train = len(pilot['key'])
    item = 'history_'+site+'.npz'
    digest = b.manifest(steps.HISTORY/'SHA256SUMS',steps.SEQUENCE)[item]
    with np.load(b.checked(steps.HISTORY/item,digest),allow_pickle=False) as history:
        rows = np.r_[ix,np.arange(train,train+len(key))]
        b.require(int(history['train_n'])==train and len(history['hour'])==train+len(key),'Wrong history')
        for k,r in [('hour',x[:,0]),('key',keys),('field',f)]:
            np.testing.assert_equal(history[k][rows],r)
        seq,mask = history['seq'][rows],history['mask'][rows]
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    series = np.empty((len(x),16,7),dtype=np.float32)
    for start in range(0,len(x),8192):
        subset = slice(start,start+8192)
        series[subset] = channels(seq[subset],mask[subset])
    static = np.zeros((len(x),7),np.float32)
    static[:,:4] = np.column_stack((np.log1p(x[:,1])/3,x[:,2],x[:,13:15]))
    static[:,4+list(b.SITES).index(site)] = 1.
    outcome = np.full(len(x),-1)
    outcome[:len(lag)] = labels(lag,2 if site=='Granada' else 4)
    b.require(np.isfinite(series).all() and np.isfinite(static).all(),'Invalid measurements')
    return dict(seq=series,static=static,outcome=outcome,key=keys,field=f,hour=x[:,0])


def store_npz(path,**values):
    with path.open('xb') as stream:
        np.savez(stream,**values)
    return b.digest(path)


def fit(seed,mode,sequence,static,y,batch,test):
    torch.manual_seed(seed)
    net = Memory()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for step,ix in enumerate(batch):
        opt.zero_grad(set_to_none=True)
        scores = net(transform(sequence[ix],mode),static[ix])
        if step==0:
            initial = scores.detach().softmax(1).numpy().copy()
        loss = nn.functional.cross_entropy(scores,y[ix])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    net.eval()
    with torch.inference_mode():
        blocks = [net(transform(sequence[ix],mode),static[ix]).softmax(1) for ix in test.split(2048)]
        forecast = torch.cat(blocks).numpy()
    return forecast,initial,{k:v.detach().numpy() for k,v in net.state_dict().items()}


def issue(pin):
    freeze(pin)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels = [inputs(site) for site in b.SITES]
    sizes = [len(v['hour']) for v in panels]
    def concatenate(key):
        return torch.from_numpy(np.concatenate([v.pop(key) for v in panels]))
    sequence,static,y = map(concatenate,('seq','static','outcome'))
    output = np.full((3,2,sum(sizes),6),np.nan,dtype=np.float32)
    offsets = np.cumsum([0,*sizes])
    stamps = {}
    for cutoff in CLOCKS:
        groups,held = [],[]
        for panel,start in zip(panels,offsets[:-1],strict=True):
            train,query = windows(panel['hour'],cutoff)
            groups.append(start+train)
            held.append(start+query)
        ids = np.concatenate(held)
        eligible = np.concatenate(groups)
        b.require((y[eligible]>=0).all().item() and not np.intersect1d(eligible,ids).size,'Wrong split')
        for j,seed in enumerate(SEEDS):
            rows = batches(groups,seed,UPDATES)
            name = f'{cutoff}_{seed}.npz'
            stamps[name] = store_npz(HOME/name,train=eligible,held=ids,batch=rows)
            for i,mode in enumerate(MODES):
                t = time.monotonic()
                pred,first,weights = fit(seed,mode,sequence,static,y,torch.from_numpy(rows),torch.from_numpy(ids))
                output[i,j,ids,:] = pred
                name = f'{cutoff}_{seed}_{mode}.npz'
                stamps[name] = store_npz(HOME/name,first=first,**weights)
                print(name,len(ids),round(time.monotonic()-t,2),flush=True)
    for site,entry,left,right in zip(b.SITES,panels,offsets[:-1],offsets[1:],strict=True):
        use = entry['hour']>=24
        z = output[:,:,left:right,:][:,:,use]
        b.require(np.isnan(output[:,:,left:right,:][:,:,~use]).all(),'Invalid early rows')
        np.testing.assert_allclose(z.sum(-1),1.,rtol=0.,atol=5.e-7)
        b.require(z.min()>0 and z.max()<=1,'Missing class probability')
        name = site+'.npz'
        stamps[name] = store_npz(HOME/name,prob=z,average=z.mean(1,dtype=float),
                                  **{k:v[use] for k,v in entry.items()})
    freeze(pin)
    for name,p in stamps.items():
        b.checked(HOME/name,p)
    note = dict(study=977,lock=pin,files=stamps,seeds=SEEDS,modes=MODES,sites=list(b.SITES),
                plan=PLAN,assessment=EVALUATION,updates=UPDATES,torch=str(torch.__version__),numpy=np.__version__)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
