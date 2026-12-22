"""915. Learn one CD4 regression with laboratory and personal reference updates."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import systems_cd4_sources as sources
from scripts.systems_cd4_personal import features as individual_features
from scripts.systems_cd4_transfer import inputs,project,check


PLAN = '5383b3368d73b8e69f7a736d8ac371ba5e12413d46b733d3a8f5067dc0281a17'
SEEDS = (5915,6915,7915)
STEPS = 3000
MEANS = ['initial','pooled','personal','separate','displaced','joint']
NET = ['network915/'+str(seed) for seed in SEEDS]+['network915/'+k for k in MEANS]
NAMES = NET+['shared916/'+k for k in MEANS[:-1]]+['shared916']


def ranks(x):
    """Normalized midranks within each specimen. Count tied values at half weight."""
    v = x.transpose(1,2).contiguous()
    ordered = v.sort().values
    bounds = torch.searchsorted(ordered,v)+torch.searchsorted(ordered,v,right=True)
    return bounds.transpose(1,2)/(2*x.size(1))


def features(x):
    log = x.log1p()
    z = (log-log.mean(1,keepdim=True))/log.std(1,correction=0,keepdim=True).clamp_min(.15)
    return torch.cat([(ranks(x)-.5)*3.,z.clamp(-4.,4.),log/3.,x==0],2)


def updates(x,q,residual):
    """Eliminate each personal coefficient from the joint normal equations."""
    gram = x.mT@x
    rhs = x.mT@residual
    eye = torch.eye(x.size(-1),dtype=x.dtype,device=x.device)
    # After elimination the shared fit weights each sufficient statistic
    # by 8 (Gram + 8 I)^-1. Retain the solves for personal back-substitution.
    reduced = torch.linalg.solve(gram+8.*eye,torch.cat([gram,rhs],2))
    constraint = reduced[:,:,:-1]
    offset = reduced[:,:,-1:]
    common = torch.linalg.solve(2.*eye+8.*constraint.sum(0),8.*offset.sum(0))
    joint = common+offset-constraint@common
    personal = torch.linalg.solve(gram+2.*eye,rhs)
    pooled = torch.linalg.solve(gram.sum(0)+2.*eye,rhs.sum(0))
    return q@joint,q@personal,q@pooled


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.initial = nn.Linear(48,1,bias=False)
        self.basis = nn.Linear(48,24)

    def forward(self,z,y):
        n = y.size(1)
        h = self.encode(z)
        mu = self.initial(h)
        basis = self.basis(h).tanh()
        basis = basis-basis[:,:n].mean(1,keepdim=True)
        residual = y-mu[:,:n]
        joint,personal,pooled = updates(basis[:,:n],basis[:,n:],residual-residual.mean(1,keepdim=True))
        pred = mu[:,n:]+torch.cat([joint,personal,pooled,torch.zeros_like(joint)],2)
        return pred-pred.mean(1,keepdim=True)+.5


def fit(bank,seed,separate):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Shared()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00012)
    weights = torch.tensor([0.,1.,0.,0.] if separate else [1.,.25,.25,.08])
    trace = []
    for _ in range(STEPS):
        x,y = sources.draw(rng,bank)
        z = features(torch.from_numpy(x))
        cd4 = torch.from_numpy(y).unsqueeze(2)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(z,ranks(cd4[:,:128]))
        mse = (prediction-ranks(cd4[:,128:])).square().mean((0,1))
        (mse@weights).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(mse.detach().numpy())
    return model.eval(),np.stack(trace)


def evaluation(site):
    x,y,q,_,ends,*_ = inputs.cohort(site)
    # Pad only after feature construction. All reference blocks have 128 rows.
    visible = [torch.from_numpy(individual_features(np.vstack([r,u]))) for r,u in zip(x,q,strict=True)]
    targets = torch.tensor(np.stack([inputs.ranks(v) for v in y]),dtype=torch.float32)
    return nn.utils.rnn.pad_sequence(visible,batch_first=True),targets.unsqueeze(2),ends


@torch.no_grad()
def infer(model,example,separate):
    z,y,ends = example
    pred = model(z,y)
    if separate:
        selected = pred[:,:,1:2]
    else:
        shifted = model(z,y.roll(1,dims=1))
        selected = torch.cat([pred[:,:,[3,2,1]],shifted[:,:,:1],pred[:,:,:1]],2)
    # No padded query influences a reference solve. Recenter real rows alone.
    rows = []
    for values,n in zip(selected.double().numpy(),np.diff(np.r_[0,ends]),strict=True):
        real = values[:n]
        rows.append(project(real-real.mean(0)+.5))
    return np.vstack(rows)


def program(root):
    listing = root/'program.sha256'
    paths = {r[66:]:r[:64] for r in listing.read_text().splitlines()}
    check(__debug__ and paths['docs/systems_cd4_shared_plan.md']==PLAN and
          all(inputs.sha(inputs.REPO/k)==v==inputs.sha(root/'repo'/k) for k,v in paths.items()),'Source changed')
    return inputs.sha(listing)


def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    bank = sources.load()
    held = {s:evaluation(s) for s in inputs.SITES}
    files = {}
    estimates = {s:[] for s in held}
    started = time.monotonic()
    for seed in SEEDS:
        for separate in [False,True]:
            model,trace = fit(bank,seed,separate)
            path = root/f'weights{seed}_{int(separate)}.npz'
            with path.open('xb') as f:
                np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
            files[path.name] = inputs.sha(path)
            replay = Shared().eval()
            with np.load(path) as f:
                replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
            for s,example in held.items():
                pred = infer(model,example,separate)
                np.testing.assert_array_equal(infer(replay,example,separate),pred)
                estimates[s].append(pred)
            print(seed,separate,round(time.monotonic()-started,2),flush=True)
    for s,blocks in estimates.items():
        joint = np.stack(blocks[::2])
        separate = np.stack(blocks[1::2])
        matrix = np.concatenate([joint[:,:,:3],separate,joint[:,:,3:]],2)
        pred = np.column_stack([matrix[:,:,-1].T,matrix.mean(0)])
        ends = held[s][2]
        check(pred.shape==(ends[-1],len(NET)) and np.isfinite(pred).all(),'Forecasts')
        path = root/(s+'.npz')
        with path.open('xb') as f:
            np.savez(f,ends=ends,pred=pred,net=NET,individual=matrix)
        files[path.name] = inputs.sha(path)
    check(lock==program(root),'Source changed')
    note = dict(study=915,plan=PLAN,lock=lock,bank=sources.PIN,test=inputs.SITES,files=files,seeds=SEEDS,
                steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(inputs.write(root/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
