"""1041. A conditional mixed model for six measured ranks at once."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import systems_protein_twins as twin
from scripts.systems_protein_mixtures import select
from scripts.systems_protein_twins import prior

PLAN = '6fe6af87c6f601129d7aedef008416f2dc63c934ef5caf01d9696d05d611e37d'
MODES = ('joint','separate','unit')
VARIANTS = (*MODES,'prior','displaced','no_personal','no_shared')
SEEDS = (5041,6041)
STEPS = 3200


def posterior(basis,precision,error,shared):
    """Solve the joint normal equations via the Schur complement of each person."""
    x = basis.flatten(1,2)
    xt = (precision@basis).flatten(1,2).mT
    gram = xt@x
    rhs = xt@error.flatten(1,2).unsqueeze(-1)
    eye = torch.eye(x.size(-1),device=x.device,dtype=x.dtype)
    if shared==0:
        return torch.linalg.solve(eye+gram,rhs).squeeze(-1)
    common = eye[:shared,:shared]+gram[:,:shared,:shared].sum(0)
    target = rhs[:,:shared].sum(0)
    if shared==x.size(-1):
        return torch.linalg.solve(common,target).T.expand(len(basis),-1)
    coupling = gram[:,shared:,:shared]
    eliminated = torch.linalg.solve(gram[:,shared:,shared:]+eye[shared:,shared:],
                                    torch.cat([coupling,rhs[:,shared:]],2))
    link,offset = eliminated[:,:,:shared],eliminated[:,:,shared:]
    cohort = torch.linalg.solve(common-(coupling.mT@link).sum(0),
                                target-(coupling.mT@offset).sum(0))
    person = offset-link@cohort
    return torch.cat([cohort.T.expand(len(basis),-1),person.squeeze(-1)],1)


class Network(nn.Module):
    def __init__(self,mode):
        super().__init__()
        prior.check(mode in MODES,'Unknown mode')
        self.mode = mode
        self.encode = nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(60,24),nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(72,64),nn.SiLU())
        self.initial = nn.Linear(64,6)
        self.basis = nn.Linear(64,6*54)
        self.noise = nn.Linear(64,18)
        # Disjoint groups of six shared and three private loadings per marker.
        self.register_buffer('mask',torch.eye(6).repeat(1,9))

    def parts(self,z,ref):
        n = ref.size(1)
        h = self.encode(z)
        summary = torch.cat([h[:,:n].mean(1),ref.log1p().mean(1)/3,(ref>0).float().mean(1)],1)
        info = self.context(summary)[:,None].expand(-1,z.size(1),-1)
        h = self.combine(torch.cat([h,info],-1))
        start = self.initial(h)
        errors = twin.center(twin.ranks(ref)-start[:,:n])
        design = self.basis(h).reshape(*h.shape[:2],6,54).tanh()
        design = design-design[:,:n].mean(1,keepdim=True)
        if self.mode=='separate':
            design = design*self.mask
        scale = .12 if self.mode=='separate' else .05
        raw = self.noise(h[:,:n])
        weight = torch.diag_embed(.15+1.7*raw[:,:,:6].sigmoid())
        if self.mode=='joint':
            factors = raw[:,:,6:].reshape(len(z),n,6,2).tanh()
            weight = weight+factors@factors.mT/2
        if self.mode=='unit':
            weight = torch.eye(6,device=z.device,dtype=z.dtype).expand_as(weight)
        return start,errors,scale*design,weight

    def forward(self,z,ref,lengths=None,reduction='both'):
        start,errors,design,weight = self.parts(z,ref)
        split = 36
        if reduction=='no_shared':
            design,split = design[:,:,:,split:],0
        elif reduction=='no_personal':
            design = design[:,:,:,:split]
        elif reduction!='both':
            raise ValueError('Unknown reduction')
        n = ref.size(1)
        coefficients = posterior(design[:,:n],weight,errors,split)
        delta = (design[:,n:].flatten(1,2)@coefficients.unsqueeze(-1)).reshape_as(start[:,n:])
        return twin.center(start[:,n:]+delta,lengths)+.5,twin.center(start[:,n:],lengths)+.5


def fit(bank,seed,mode,steps=STEPS):
    torch.manual_seed(seed)
    stream = np.random.default_rng(seed)
    augmentation = np.random.default_rng(seed+10000)
    model = Network(mode)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00012)
    trace = []
    for i in range(steps):
        x,y = twin.draw(stream,bank)
        indices = np.arange(6)[:,None],select(torch.from_numpy(y),augmentation,'shift')
        labels = torch.from_numpy(y[indices])
        visible = twin.features(torch.from_numpy(x[indices]))
        target = twin.ranks(labels[:,128:])
        optimizer.zero_grad(set_to_none=True)
        final,start = model(visible,labels[:,:128])
        costs = torch.stack([(p-target).square().mean() for p in (final,start)])
        (costs[0]+.15*costs[1]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(costs.detach().tolist())
        if (i+1)%400==0:
            print(seed,mode,i+1,np.mean(trace[-400:],axis=0),flush=True)
    return model.eval(),np.asarray(trace)


def locked(root):
    manifest = root/'net.sha256'
    for row in manifest.read_text().splitlines():
        pin,name = row.split('  ')
        prior.checked(root/'repo'/name,pin)
        prior.checked(prior.REPO/name,pin)
    prior.checked(prior.REPO/'docs/protein1041_plan.md',PLAN)
    return prior.digest(manifest)


def train(root,seed,pin):
    prior.check(locked(root)==pin and seed in SEEDS,'Frozen training source')
    bank = twin.load()
    files = {}
    for mode in MODES:
        start = time.monotonic()
        model,trace = fit(bank,seed,mode)
        path = root/f'weights{seed}_{mode}.npz'
        with path.open('xb') as f:
            np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
        files[path.name] = prior.digest(path)
        print(mode,round(time.monotonic()-start,1),files[path.name],flush=True)
    prior.check(locked(root)==pin,'Source changed')
    record = dict(seed=seed,files=files,plan=PLAN,lock=pin,training=twin.sources.PIN,
                  steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(prior.write(root/f'fit{seed}.json',record),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
