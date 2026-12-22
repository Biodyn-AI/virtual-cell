"""941. Predict CD4 ranks using a second fit informed by deleted-row errors."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import systems_cd4_marginal as prior
from scripts.systems_cd4_marginal import earlier, shared, sources, inputs, check, project


PLAN = 'e53334a13d902a4d55cd22a7a6ce7986dda7eb3db4a5ccb1b92228ddc5c6205f'
SEEDS = (5941,6941,7941)
STEPS = 4000
FITS = ('full','rank_only','no_error')
MODES = ('uniform','no_error','rank_only','displaced','full')
RAW = ['precision941/'+str(k) for k in (*SEEDS,'initial',*MODES)]


def regress(x,t,w,influence=False):
    """Minimize weighted squared error plus 2 ||common||² + 8 sum ||personal||²."""
    eye = torch.eye(x.size(-1),device=x.device,dtype=x.dtype)
    cross = x.mT*w.mT
    gram = cross@x
    local = torch.linalg.solve(gram+8*eye,eye.expand_as(gram))
    offset = local@(cross@t)
    carry = 8*local
    system = 2*eye+(carry@gram).sum(0)
    common = torch.linalg.solve(system,8*offset.sum(0))
    beta = offset+carry@common
    if not influence:
        return beta
    # The diagonal has one term from the local solve and another through
    # that person's contribution to the shared coefficients.
    link = x@carry
    via_shared = torch.linalg.solve(system,link.mT).mT
    leverage = w*((x@local)*x+via_shared*link).sum(2,keepdim=True)
    return beta,leverage


class Precision(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.basis = nn.Linear(48,20)
        self.reweight = nn.Sequential(nn.Linear(56,24),nn.SiLU(),nn.Linear(24,1))
        self.decode = nn.Sequential(nn.Linear(60,48),nn.SiLU(),nn.Linear(48,1,bias=False))

    def forward(self,z,y,mode):
        n = y.size(1)
        h = self.encode(z)
        intercept = torch.ones_like(z[:,:,:1])
        basis = torch.cat([intercept,self.basis(h).tanh()],2)
        x,q = basis[:,:n],basis[:,n:]
        rank = shared.ranks(y[:,:,None]).to(y.dtype)-.5
        log = y.log1p()
        # Columns 12 to 17 are log1p counts divided by three, including
        # the four markers used in the visible-count contrast.
        auxiliary = torch.stack([(y>0).to(y.dtype),log/3.,log-3*z[:,:n,13:17].mean(2)],2)
        if mode=='rank_only':
            auxiliary = torch.zeros_like(auxiliary)
        target = torch.cat([rank,auxiliary],2)
        weight = torch.ones_like(rank)
        first,leverage = regress(x,target,weight,True)
        error = (target-x@first)/(1.-leverage).clamp_min(1.e-5)
        if mode=='no_error':
            error = torch.zeros_like(error)
        if mode not in ('no_error','uniform'):
            adapted = self.reweight(torch.cat([h[:,:n],error,error.abs()],2))
            weight = .05+adapted.sigmoid()
            weight = weight/weight.mean(1,keepdim=True)
        second = regress(x,torch.cat([target,error.abs()],2),weight)
        old,new = q@first,q@second
        correction = self.decode(torch.cat([h[:,n:],old,new],2))
        return torch.cat([new[:,:,:1]+correction,old[:,:,:1],new[:,:,4:5]],2),weight


def fit(bank,seed,mode):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng([941,seed])
    model = Precision()
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
    trace = []
    for _ in range(STEPS):
        x,y = sources.draw(rng,bank)
        fraction = 1.
        if noise.random()<.5:
            fraction = 10.**noise.uniform(-1.,0.)
            y = noise.binomial(y.astype(np.int64),fraction).astype(np.float32)
        z = earlier.features(torch.from_numpy(x))
        cd4 = torch.from_numpy(y)
        opt.zero_grad(set_to_none=True)
        pred,w = model(z,cd4[:,:128],mode)
        ranks = shared.ranks(cd4[:,128:,None])
        centered = pred[:,:,:2]-pred[:,:,:2].mean(1,keepdim=True)
        mse = (centered+.5-ranks).square().mean((0,1))
        (mse[0]+.15*mse[1]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        trace.append([*mse.detach().tolist(),fraction,w.detach().std().item()])
    return model.eval(),np.asarray(trace)


@torch.no_grad()
def infer(model,example,mode):
    z,y,ends = example
    values,w = model(z,y.roll(1,1) if mode=='displaced' else y,mode)
    parts = []
    for row,n in zip(values.double().numpy(),np.diff(np.r_[0,ends]),strict=True):
        active = row[:n]
        parts.append(np.column_stack([project(active[:,:2]),active[:,2]]))
    return np.vstack(parts),w.numpy()


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_precision_plan.md',PLAN)
    return prior.program(root)


def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    bank = sources.load()
    held = {s:earlier.evaluation(s) for s in inputs.SITES}
    files = {}
    forecasts = {s:[] for s in held}
    started = time.monotonic()
    for seed in SEEDS:
        runs = {s:{} for s in held}
        for mode in FITS:
            model,trace = fit(bank,seed,mode)
            path = root/f'weights{seed}_{mode}.npz'
            with path.open('xb') as f:
                np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
            files[path.name] = inputs.sha(path)
            replay = Precision().eval()
            with np.load(path) as f:
                replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
            for site,example in held.items():
                for variant in (('uniform','displaced','full') if mode=='full' else (mode,)):
                    runs[site][variant] = infer(replay,example,variant)
            print(seed,mode,round(time.monotonic()-started,2),flush=True)
        for site in held:
            forecasts[site].append(runs[site])
    for site,items in forecasts.items():
        matrix = np.stack([np.stack([r[k][0] for k in MODES],1) for r in items])
        weights = np.stack([np.stack([r[k][1] for k in MODES],1) for r in items])
        terms = matrix.mean(0)
        ends = held[site][2]
        pred = np.column_stack([matrix[:,:,-1,0].T,terms[:,-1,1],terms[:,:,0]])
        check(pred.shape==(ends[-1],len(RAW)) and np.isfinite(matrix).all(),'Predictions')
        check((weights>0).all() and np.isfinite(weights).all(),'Reference weights')
        np.testing.assert_allclose(weights.mean(3),1.,atol=5.e-7)
        for person in np.split(pred,ends[:-1]):
            np.testing.assert_allclose(person,project(person),rtol=0.,atol=2.e-11)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,individual=matrix,terms=terms,weights=weights,ends=ends,names=RAW)
        files[path.name] = inputs.sha(path)
    check(lock==program(root),'Changed program')
    record = dict(study=941,plan=PLAN,lock=lock,bank=sources.PIN,test=inputs.SITES,files=files,
                  seeds=SEEDS,steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(inputs.write(root/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
