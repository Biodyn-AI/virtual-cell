"""1048. Episodic reconstruction of six missing markers in a changing panel."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import systems_protein_twins as twin
from scripts.systems_protein_mixtures import select
from scripts.systems_protein_twins import ranks, prior

VISIBLE = list(range(5))
HIDDEN = list(range(5,11))
SEEDS = (5048,6048)
ARMS = ('full','fixed','clean')
STEPS = 4800
PLAN = '35fc6c865d504b937bb044313f2feead9e2c285c0342cb0d4bc7a348cc8c63cd'


def features(visible,measured):
    """Expand only the visible subset. An absent channel and a zero count differ."""
    v = visible.transpose(1,2).contiguous()
    ordered = v.sort().values
    left = torch.searchsorted(ordered,v).transpose(1,2)
    right = torch.searchsorted(ordered,v,right=True).transpose(1,2)
    log = visible.log1p()
    z = (log-log.mean(1,keepdim=True))/log.std(1,correction=0,keepdim=True).clamp_min(.15)
    parts = [log/3,z.clamp(-4,4),3*((left+right)/(2*v.size(2))-.5),
             (right-left)/v.size(2),log-log.mean(2,keepdim=True),torch.ones_like(log)]
    out = log.new_zeros(*log.shape[:2],6,11)
    out[:,:,:,measured] = torch.stack(parts,2)
    return out.flatten(2)


def pooled(x,t):
    """Leave a reference's response out of its own first-stage ridge prediction."""
    n = t.size(1)
    a = x[:,:n].reshape(-1,x.size(-1))
    gram = a.T@a+3*torch.eye(a.size(1),dtype=a.dtype,device=a.device)
    smoother = torch.linalg.solve(gram,a.T)
    hat = (a*smoother.T).sum(1).reshape(len(t),n,1)
    prediction = x@(smoother@t.flatten(0,1))
    deleted = (prediction[:,:n]-hat*t)/(1-hat).clamp_min(1.e-5)
    return torch.cat([deleted,prediction[:,n:]],1)


def basis(raw,n):
    x = raw.tanh()
    return x-x[:,:n].mean(1,keepdim=True)


class Recover(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(66,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.prior = nn.Linear(64,11)
        self.shared = nn.Linear(64,32)
        self.personal = nn.Sequential(nn.Linear(97,48),nn.SiLU(),nn.Linear(48,24))
        self.decode = nn.Sequential(nn.Linear(64+4*33,96),nn.SiLU(),nn.Linear(96,11))

    def forward(self,z,ref,hidden,lengths=None):
        n = ref.size(1)
        h = self.encode(z)
        start = self.prior(h)
        # Keep every target in its physical channel even when the panel changes.
        rank = ranks(ref)-.5
        observed = torch.cat([rank-start[:,:n,hidden],(ref>0).float(),rank.abs()],dim=2)
        t = z.new_zeros(len(z),n,3,11)
        t[:,:,:,hidden] = observed.reshape(len(z),n,3,6)
        t = t.flatten(2)
        average = t.mean(1,keepdim=True)
        shared = pooled(basis(self.shared(h),n),t-average)
        remaining = t-shared[:,:n]
        remaining = remaining-remaining.mean(1,keepdim=True)
        x = basis(self.personal(torch.cat([h,shared],2)),n)
        a = x[:,:n]
        eye = torch.eye(24,device=a.device,dtype=a.dtype)
        private = x[:,n:]@torch.linalg.solve(a.mT@a+6.*eye,a.mT@remaining)
        pooled_query = shared[:,n:]
        local = remaining.abs().mean(1,keepdim=True)
        summary = torch.cat([h[:,n:],pooled_query,private,average.expand_as(private),
                             local.expand_as(private)],2)
        base = start[:,n:]
        first = base+pooled_query[:,:,:11]
        final = first+private[:,:,:11]+self.decode(summary)
        return tuple(twin.center(y[:,:,hidden],lengths)+.5 for y in (final,first,base))


def loss(pred,truth):
    return torch.stack([w*(p-truth).square().mean() for p,w in zip(pred,(1.,.2,.1),strict=True)])


def variation(batch,seed,step,arm):
    rng = np.random.default_rng([seed,step,1048])
    change = rng.random()<.45 and step<3600
    proposal = sorted(rng.choice(11,5,replace=False).tolist())
    measured = proposal if change and arm!='fixed' else VISIBLE
    if rng.random()<.6 and arm!='clean':
        keep = rng.uniform(.3,1.,11)
        retained = rng.binomial(batch.astype(np.int64),keep)
        background = rng.uniform(0.,.6,11)*rng.lognormal(-.125,.5,(*batch.shape[:2],1))
        scale = np.exp(rng.uniform(-np.log(6.),np.log(6.),11))
        batch = ((retained+rng.poisson(background))*scale).astype(np.float32)
    return batch,measured


def training(bank,seed,arm):
    torch.manual_seed(seed)
    stream = np.random.default_rng(seed)
    shift = np.random.default_rng(seed+10000)
    model = Recover()
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
    trace,panels = [],[]
    for step in range(STEPS):
        x,y = twin.draw(stream,bank)
        rows = np.arange(6)[:,None],select(torch.from_numpy(y),shift,'shift')
        batch,measured = variation(np.concatenate([x[rows],y[rows]],2),seed,step,arm)
        hidden = [j for j in range(11) if j not in measured]
        cells = torch.from_numpy(batch)
        opt.zero_grad(set_to_none=True)
        out = model(features(cells[:,:,measured],measured),cells[:,:128,hidden],hidden)
        terms = loss(out,ranks(cells[:,128:,hidden]))
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        trace.append(terms.detach().tolist())
        panels.append(measured)
        if (step+1)%600==0:
            print(seed,arm,step+1,np.mean(trace[-600:],0),flush=True)
    return model.eval(),np.asarray(trace),np.asarray(panels)


def frozen(root,kind,pin):
    prior.checked(prior.REPO/'docs/protein1048_plan.md',PLAN)
    for line in prior.checked(root/(kind+'.sha256'),pin).read_text().splitlines():
        h,name = line.split('  ',1)
        prior.checked(root/'repo'/name,h)
        prior.checked(prior.REPO/name,h)


def train(root,seed,lock):
    if seed not in SEEDS or not __debug__:
        raise ValueError('Require planned seed and checks')
    frozen(root,'net',lock)
    bank = twin.load()
    files = {}
    for arm in ARMS:
        start = time.monotonic()
        model,trace,panels = training(bank,seed,arm)
        path = root/f'weights{seed}_{arm}.npz'
        with path.open('xb') as f:
            np.savez(f,trace=trace,panels=panels,**{k:v.numpy() for k,v in model.state_dict().items()})
        files[path.name] = prior.digest(path)
        print(arm,round(time.monotonic()-start,1),files[path.name],flush=True)
    frozen(root,'net',lock)
    print(prior.write(root/f'fit{seed}.json',dict(seed=seed,files=files,plan=PLAN,
          lock=lock,training=twin.sources.PIN,steps=STEPS)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
