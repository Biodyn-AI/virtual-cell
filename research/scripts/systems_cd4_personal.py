"""903. Learn a participant-level CD4 regression update on repeated reference sets."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import systems_cd4_transfer as previous
from scripts.systems_cd4_transfer import inputs,prior,project,check


PLAN = '1b774fe9396d6ef37ce11f5c8f6e1e3188b2eacbab7bb0bbcfc75cecc26d5984'
SITES = inputs.SITES
SEEDS = (5903,6903,7903)
STEPS = 2000
NET = ['neural903/'+str(seed) for seed in SEEDS]+['neural903/'+m for m in ['shared','regression','displaced','full']]
BLENDS = ['personal903/'+m for m in ['shared','regression','displaced']]+['personal903']
NAMES = NET+BLENDS


def features(v):
    log = np.log1p(v.astype(float))
    z = (log-log.mean(0))/log.std(0).clip(.15)
    return np.column_stack([(inputs.ranks(v)-.5)*3.,np.clip(z,-4.,4.),log/3.,v==0]).astype('f')


def sources(train,test):
    check(any((train,test)==previous.split(j) for j in range(3)),'Unexpected laboratory pair')
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    sites = {}
    for site in train:
        x,y,q,*_ = inputs.cohort(site)
        people = []
        for key,a,b,u in zip(metadata[site],x,y,q,strict=True):
            raw = reader(site,key)
            np.testing.assert_array_equal(raw[:,1],u[:,5])
            people.append((features(np.vstack([a,u])),np.r_[b,raw[:,0]]))
        sites[site] = people
    return sites


def episode(rng,people):
    x,y = people[rng.integers(len(people))]
    sample = rng.choice(len(y),224,replace=False)
    ref,query = sample[:128],sample[128:]
    return x[ref],x[query],inputs.ranks(y[ref]),inputs.ranks(y[query])


def solve(x,q,err):
    """Fit on 128 centered reference features and apply to new cells, retaining gradients."""
    mean = x.mean(1,keepdim=True)
    z = x-mean
    beta = torch.linalg.solve(z.mT@z+2.*torch.eye(x.size(-1),dtype=x.dtype),z.mT@err)
    return (q-mean)@beta


class Personal(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.initial = nn.Linear(48,1,bias=False)
        self.basis = nn.Linear(48,24)
        self.embeddings = nn.Linear(48,32,bias=False)
        self.combine = nn.Sequential(nn.Linear(53,32),nn.SiLU(),nn.Linear(32,1,bias=False))

    def forward(self,x,q,y):
        n = x.size(1)
        z = self.encode(torch.cat([x,q],1))
        mu = self.initial(z)
        err = y-.5-(mu[:,:n]-mu[:,:n].mean(1,keepdim=True))
        basis = self.basis(z).tanh()
        change = solve(basis[:,:n],basis[:,n:],err)
        # Each head compares cells in its own space. The query squared norm
        # cancels from the softmax, leaving dot products and reference lengths.
        h = self.embeddings(z).reshape(len(x),-1,4,8).transpose(1,2)
        ref = h[:,:,:n]
        scores = h[:,:,n:]@ref.mT-.5*ref.square().sum(-1).unsqueeze(2)
        pooled = (scores.softmax(-1)@err[:,None]).squeeze(-1).transpose(1,2)
        residual = self.combine(torch.cat([z[:,n:],4.*change,4.*pooled],2))
        outputs = mu[:,n:]+torch.cat([torch.zeros_like(change),change,change+residual],2)
        return outputs-outputs.mean(1,keepdim=True)+.5


def fit(sites,seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Personal()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00012)
    trace = []
    for _ in range(STEPS):
        examples = [episode(rng,people) for people in sites.values() for _ in range(2)]
        x,q,y,t = [torch.as_tensor(np.stack(v),dtype=torch.float32) for v in zip(*examples,strict=True)]
        optimizer.zero_grad(set_to_none=True)
        pred = model(x,q,y.unsqueeze(2))
        mse = (pred-t.unsqueeze(-1)).square().mean((0,1))
        loss = mse@torch.tensor([.08,.25,1.])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(mse.detach().numpy())
    return model.eval(),np.stack(trace)


@torch.no_grad()
def infer(model,examples):
    out = []
    for z,b in examples:
        x = torch.from_numpy(z[None,:128])
        q = torch.from_numpy(z[None,128:])
        y = torch.tensor(inputs.ranks(b)[None,:,None],dtype=torch.float32)
        direct = model(x,q,y)[0]
        displaced = model(x,q,y.roll(1,dims=1))[0,:,2:]
        out.append(project(torch.cat([direct,displaced],1).double().numpy()))
    return np.vstack(out)


def program(root):
    listing = root/'program.sha256'
    paths = {r[66:]:r[:64] for r in listing.read_text().splitlines()}
    check(__debug__ and paths['docs/systems_cd4_personal_plan.md']==PLAN and
          all(inputs.sha(inputs.REPO/k)==v==inputs.sha(root/'repo'/k) for k,v in paths.items()),'Source changed')
    return inputs.sha(listing)


def issue(root,index):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    train,test = previous.split(index)
    sites = sources(train,test)
    held = {}
    for s in test:
        x,y,q,_,ends,*_ = inputs.cohort(s)
        held[s] = ([(features(np.vstack([a,u])),b) for a,b,u in zip(x,y,q,strict=True)],ends)
    files = {}
    estimates = {s:[] for s in test}
    started = time.monotonic()
    for seed in SEEDS:
        model,trace = fit(sites,seed)
        path = root/f'weights{index}_{seed}.npz'
        with path.open('xb') as f:
            np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
        files[path.name] = inputs.sha(path)
        replay = Personal().eval()
        with np.load(path) as f:
            replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
        for s in test:
            pred = infer(model,held[s][0])
            np.testing.assert_array_equal(infer(replay,held[s][0]),pred)
            estimates[s].append(pred)
        print(index,seed,round(time.monotonic()-started,2),flush=True)
    for s in test:
        matrix = np.stack(estimates[s])
        pred = np.column_stack([matrix[:,:,2].T,matrix.mean(0)[:,[0,1,3,2]]])
        check(pred.shape==(held[s][1][-1],len(NET)) and np.isfinite(pred).all(),'Forecasts')
        path = root/(s+'.npz')
        with path.open('xb') as f:
            np.savez(f,ends=held[s][1],pred=pred,net=NET,individual=matrix)
        files[path.name] = inputs.sha(path)
    check(lock==program(root),'Source changed')
    note = dict(study=903,plan=PLAN,lock=lock,train=train,test=test,files=files,seeds=SEEDS,
                steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]))
