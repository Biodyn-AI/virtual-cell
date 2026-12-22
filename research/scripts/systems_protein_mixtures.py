"""964. Learn cross-specimen transfer under changes in training cell composition."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import systems_protein_twins as twin
from scripts.systems_protein_twins import prior, ranks, project, center


PLAN = '65df23f362ccb45720b5ee337698d0dd92f67e8331292e54ac6139f32f92343d'
SEEDS = (5964,6964,7964)
MODES = ('shift','natural','permuted')
STEPS = 4000
NAMES = ['mixtures964/'+str(k) for k in (*SEEDS,'prior','peer','displaced','natural','permuted','shift')]


def select(y,rng,mode):
    """Weighted sampling is confined to the source bank. Remove ordering information."""
    prior.check(mode in MODES and y.shape==(6,768,6),'Training sample')
    active = rng.random()<.6
    v = ranks(y).numpy()-.5
    axes = np.stack([v[:,:,0]-v[:,:,1],v[:,:,2]-v[:,:,3],
                     v[:,:,4]-v[:,:,:4].mean(2),v[:,:,5]],axis=-1)
    slopes = 1.6*rng.normal(size=4)+.8*rng.normal(size=(6,4))
    shuffled = rng.permuted(np.broadcast_to(np.arange(768),(6,768)),axis=1)
    if mode=='permuted':
        axes = axes[np.arange(6)[:,None],shuffled]
    scores = rng.gumbel(size=(6,768))
    if active and mode!='natural':
        scores += np.einsum('ijk,ik->ij',axes,slopes).clip(-3,3)
    # Index order within the chosen set is independent of the order of its weights.
    chosen = np.sort(np.argpartition(scores,256,axis=1)[:,256:],axis=1)
    return rng.permuted(chosen,axis=1)


def regress(features,target,peer):
    n = target.size(1)
    x = features-features[:,:n].mean(1,keepdim=True)
    ref = x[:,:n]
    gram = ref.mT@ref
    rhs = ref.mT@target
    if peer:
        # Keep the effective reference size fixed when the number of people changes.
        prior.check(len(x)>1,'No peers')
        gram = gram.sum(0)-gram
        rhs = rhs.sum(0)-rhs
    penalty = 4*(len(x)-1)/5 if peer else 8.
    eye = torch.eye(features.size(2),device=x.device,dtype=x.dtype)
    return x@torch.linalg.solve(gram+penalty*eye,rhs)


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.prior = nn.Linear(48,6)
        self.peer = nn.Linear(48,24)
        self.personal = nn.Linear(66,24)
        self.decoder = nn.Sequential(nn.Linear(102,48),nn.SiLU(),nn.Linear(48,6))

    def forward(self,z,ref,lengths=None):
        n = ref.size(1)
        rank = ranks(ref)
        def responses(estimate):
            error = rank-estimate[:,:n]
            return torch.cat([error,error.abs(),ref>0],2)

        hidden = self.encode(z)
        start = .5+self.prior(hidden)
        transfer = regress(self.peer(hidden).tanh(),responses(start),True)
        intermediate = start+transfer[:,:,:6]
        context = torch.cat([hidden,transfer],2)
        target = responses(intermediate)
        adjustment = regress(self.personal(context).tanh(),target,False)
        means = target.mean(1,keepdim=True).expand_as(adjustment)
        details = torch.cat([context[:,n:],adjustment[:,n:],means[:,n:]],2)
        final = intermediate[:,n:]+adjustment[:,n:,:6]+self.decoder(details)
        return tuple(.5+center(x,lengths) for x in (start[:,n:],intermediate[:,n:],final))


def fit(bank,seed,mode,steps=STEPS):
    torch.manual_seed(seed)
    stream = np.random.default_rng(seed)
    augmentation = np.random.default_rng(seed+10000)
    model = Transfer()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00012)
    loss_weights = torch.tensor([.05,.15,1.])
    trace = []
    for _ in range(steps):
        x,y = twin.draw(stream,bank)
        pos = np.arange(6)[:,None],select(torch.from_numpy(y),augmentation,mode)
        labels = torch.from_numpy(y[pos])
        targets = ranks(labels[:,128:])
        optimizer.zero_grad(set_to_none=True)
        predictions = model(twin.features(torch.from_numpy(x[pos])),labels[:,:128])
        loss = torch.stack([(p-targets).square().mean() for p in predictions])
        (loss_weights@loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(loss.detach().tolist())
    return model.eval(),np.asarray(trace)


def train(root,seed):
    lock = twin.program(root)
    prior.check(seed in SEEDS,'Seed')
    bank = twin.load()
    started = time.monotonic()
    files = {}
    for mode in MODES:
        model,trace = fit(bank,seed,mode)
        path = root/f'weights{seed}_{mode}.npz'
        with path.open('xb') as f:
            np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
        files[path.name] = prior.digest(path)
        print(seed,mode,round(time.monotonic()-started,2),flush=True)
    prior.check(twin.program(root)==lock,'Training source changed')
    record = dict(seed=seed,files=files,plan=PLAN,lock=lock,training=twin.sources.PIN,steps=STEPS)
    print(prior.write(root/f'fit{seed}.json',record),flush=True)


@torch.no_grad()
def forecasts(nets,z,ref,ends):
    length = torch.from_numpy(np.diff(np.r_[0,ends]))
    def feasible(output):
        return np.vstack([project(p[:n]) for p,n in zip(output.numpy(),length,strict=True)])
    seeds = []
    for seed in SEEDS:
        start,peer,final = nets[seed,'shift'](z,ref,length)
        displaced = nets[seed,'shift'](z,ref.roll(1,1),length)[-1]
        controls = [nets[seed,m](z,ref,length)[-1] for m in MODES[1:]]
        seeds.append(np.stack([feasible(a) for a in (start,peer,displaced,*controls,final)]))
    return np.concatenate([np.stack(seeds)[:,-1],np.mean(seeds,axis=0)])


def issue(root,pins):
    lock = twin.program(root)
    nets,files = {},{}
    for seed,pin in zip(SEEDS,pins,strict=True):
        note = prior.read(prior.checked(root/f'fit{seed}.json',pin))
        prior.check(note['lock']==lock and note['seed']==seed and note['training']==twin.sources.PIN
                    and note['plan']==PLAN and note['steps']==STEPS,'Changed weights')
        for mode in MODES:
            name = f'weights{seed}_{mode}.npz'
            net = Transfer().eval()
            with np.load(prior.checked(root/name,note['files'][name])) as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
                prior.check(f['trace'].shape==(STEPS,3) and np.isfinite(f['trace']).all(),'Training trace')
            nets[seed,mode] = net
            files[name] = note['files'][name]
    manifest = prior.read(prior.checked(prior.BANK/'manifest.json',prior.MANIFEST))
    prior.check(list(manifest['sites'])==prior.SITES and manifest['targets']==prior.TARGETS,'Changed labels')
    count = 0
    for site,people in manifest['sites'].items():
        ids,z,ref,ends = twin.example(people)
        pred = forecasts(nets,z,ref,ends)
        prior.check(pred.shape==(len(NAMES),len(ids),6) and np.isfinite(pred).all(),'Predictions')
        for group in np.split(pred,ends[:-1],axis=1):
            np.testing.assert_allclose(group.mean(1),.5,atol=2.e-12,rtol=0.)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,ids=ids,ends=ends,names=NAMES)
        files[path.name] = prior.digest(path)
        count += len(ids)
        print(site,len(ids),flush=True)
    prior.check(count==107323 and twin.program(root)==lock,'Incomplete issue')
    print(prior.write(root/'issued.json',dict(study=964,lock=lock,plan=PLAN,training=twin.sources.PIN,
               files=files,sites=prior.SITES,names=NAMES,fits=pins,steps=STEPS,torch=str(torch.__version__),
               numpy=np.__version__)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(sys.argv[1])
    prior.checked(prior.REPO/'docs/systems_protein_mixtures_plan.md',PLAN)
    if sys.argv[2]=='issue':
        issue(output,sys.argv[3:])
    else:
        train(output,int(sys.argv[2]))
