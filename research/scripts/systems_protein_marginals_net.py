"""1020. Continuous quantile curves with an exact panel-wide rank constraint."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn

from scripts import systems_protein_twins as twin
from scripts.systems_protein_spectrum_net import encode, frequencies
from scripts.systems_protein_mixtures import select
from scripts.systems_protein_twins import prior, ranks

PLAN = '3e7d96c7d1d221af1a0a93a138df3c9b39831dbac6cb36cfd8465b8a21a8338d'
SEEDS = (5013,6013)
MODES = ('balanced','no_balance','no_pinball','midpoint')
STEPS = 3200


def program(root):
    prior.checked(prior.REPO/'docs/systems_protein_marginals_plan.md',PLAN)
    return twin.program(root)


def transform(knots,balance):
    """Integrate F(Q(p)) over p by sweeping the population density jumps."""
    if not balance:
        return twin.center(knots.sum(-1)/8)+.5,knots
    x = knots.transpose(1,2).double()
    zeros = torch.zeros_like(x[...,:1])
    widths = torch.cat([zeros,x,zeros+1.],-1).diff(dim=-1)
    density = (8*x.size(2)*widths).reciprocal()
    start = density[...,0].sum(-1,keepdim=True)
    jumps = density.diff(dim=-1).flatten(-2)
    ordered,perm = x.flatten(-2).sort()
    pdf = torch.cat([start,jumps.gather(-1,perm)],-1).cumsum(-1)
    dx = torch.cat([start*0.,ordered,start*0.+1.],-1).diff(dim=-1)
    mass = pdf*dx
    cdf = mass.cumsum(-1)
    area = ((cdf-.5*mass)*dx).cumsum(-1)

    def back(values):
        return torch.zeros_like(ordered).scatter(-1,perm,values[...,:-1]).reshape_as(x)

    integral = torch.cat([zeros,back(area),area[...,-1:,None].expand_as(zeros)],-1)
    mean = (integral.diff(dim=-1)/widths).mean(-1)
    return mean.transpose(1,2),back(cdf).transpose(1,2)


def pinball(curves,labels,midpoint):
    values = labels.mT.contiguous()
    ordered = values.sort(-1).values
    lo = torch.searchsorted(ordered,values).mT.unsqueeze(-1)/labels.size(1)
    hi = torch.searchsorted(ordered,values,right=True).mT.unsqueeze(-1)/labels.size(1)
    mid = (lo+hi)*.5
    p = torch.arange(1,8,dtype=curves.dtype)/8
    # E[(q-U)+] with U uniformly distributed on the observed rank interval.
    tail = ((curves-mid).relu() if midpoint else
            ((curves-lo).relu().square()-(curves-hi).relu().square())/(2*(hi-lo)))
    return (p*(mid-curves)+tail).mean()


class Network(nn.Module):
    def __init__(self,mode):
        super().__init__()
        prior.check(mode in MODES,'Unknown network')
        self.mode = mode
        self.register_buffer('w',frequencies('axis'))
        self.encode = nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.initial = nn.Linear(48,6)
        self.basis = nn.Linear(48,24)
        self.decode = nn.Sequential(nn.Linear(180,64),nn.SiLU())
        self.shape = nn.Linear(64,48)

    def forward(self,z,references):
        prior.check(references.shape==(len(z),128,6),'Paired examples only')
        hidden = self.encode(z)
        start = self.initial(hidden)
        basis = self.basis(hidden).tanh()
        basis = basis-basis[:,:128].mean(1,keepdim=True)
        measured = ranks(references)-.5
        errors = measured-start[:,:128]
        wave = encode(measured,self.w)
        target = torch.cat([errors,errors.abs(),references>0,wave],2)
        mean = target.mean(1,keepdim=True)
        adjust = twin.update(basis[:,:128],basis[:,128:],target-mean)
        query = self.decode(torch.cat([hidden[:,128:],adjust,mean.expand_as(adjust)],2))
        baseline = start[:,128:]
        slope = .5-(torch.arange(8)+.5)/8
        logits = self.shape(query).reshape(len(z),-1,6,8)
        logits = logits+(baseline+adjust[:,:,:6]).unsqueeze(-1)*slope/slope.square().mean()
        lengths = .95*logits.softmax(-1)+.05/8
        return lengths.cumsum(-1)[...,:-1],baseline


def step(model,x,y,rng):
    # All selection on complete outcomes is restricted to training specimens.
    indices = np.arange(6)[:,None],select(torch.from_numpy(y),rng,'shift')
    labels = torch.from_numpy(y[indices])
    visible = twin.features(torch.from_numpy(x[indices]))
    knots,start = model(visible,labels[:,:128])
    prediction,curves = transform(knots,model.mode!='no_balance')
    target = ranks(labels[:,128:])
    auxiliary = pinball(curves,labels[:,128:],model.mode=='midpoint')
    return torch.stack([(prediction-target).square().mean(),.15*(twin.center(start)+.5-target).square().mean(),
                        (0. if model.mode=='no_pinball' else .25)*auxiliary])


def fit(bank,seed,mode,steps=STEPS):
    torch.manual_seed(seed)
    stream = np.random.default_rng(seed)
    augmentation = np.random.default_rng(seed+10000)
    model = Network(mode)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00012)
    trace = []
    for _ in range(steps):
        x,y = twin.draw(stream,bank)
        optimizer.zero_grad(set_to_none=True)
        losses = step(model,x,y,augmentation)
        losses.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(losses.detach().tolist())
    return model.eval(),np.asarray(trace)


def train(root,seed):
    lock = program(root)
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
    prior.check(program(root)==lock,'Training source changed')
    record = dict(seed=seed,files=files,plan=PLAN,lock=lock,training=twin.sources.PIN,steps=STEPS)
    return prior.write(root/f'fit{seed}.json',record)


@torch.no_grad()
def estimates(nets,z,ref,ends):
    lengths = np.diff(np.r_[0,ends])
    by_seed,shapes = [],[]
    for seed in SEEDS:
        variants,curves = [],[]
        for mode in MODES:
            knots = nets[seed,mode](z,ref)[0]
            # Do not let padding or other people contribute even a single knot.
            ranks_and_shapes = [transform(k[None,:n].double(),mode!='no_balance')
                                for k,n in zip(knots,lengths,strict=True)]
            variants.append(np.vstack([twin.project(p[0].numpy()) for p,_ in ranks_and_shapes]))
            curves.append(np.vstack([c[0].numpy() for _,c in ranks_and_shapes]))
        by_seed.append(variants)
        shapes.append(curves)
    return np.stack(by_seed),np.mean(shapes,axis=0)


def issue(root,pins):
    lock = program(root)
    nets = {}
    for seed,pin in zip(SEEDS,pins,strict=True):
        note = prior.read(prior.checked(root/f'fit{seed}.json',pin))
        prior.check(note['lock']==lock and note['seed']==seed and note['training']==twin.sources.PIN
                    and note['plan']==PLAN and note['steps']==STEPS,'Changed weights')
        for mode in MODES:
            name = f'weights{seed}_{mode}.npz'
            net = Network(mode).eval()
            with np.load(prior.checked(root/name,note['files'][name])) as f:
                np.testing.assert_array_equal(f['w'],net.w)
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
                prior.check(f['trace'].shape==(STEPS,3) and np.isfinite(f['trace']).all(),'Training trace')
            nets[seed,mode] = net
    manifest = prior.read(prior.checked(prior.BANK/'manifest.json',prior.MANIFEST))
    prior.check(list(manifest['sites'])==prior.SITES and manifest['targets']==prior.TARGETS,'Changed labels')
    count,files = 0,{}
    target = root/'profiles'
    target.mkdir()
    for site,people in manifest['sites'].items():
        ids,z,ref,ends = twin.example(people)
        pred,knots = estimates(nets,z,ref,ends)
        prior.check(pred.shape==(2,4,len(ids),6) and np.isfinite(pred).all(),'Predictions')
        prior.check(knots.shape==(4,len(ids),6,7) and np.all(knots[...,1:]>knots[...,:-1])
                    and knots.min()>0 and knots.max()<1,'Quantile curves')
        for group in np.split(pred,ends[:-1],axis=2):
            np.testing.assert_allclose(group.mean(2),.5,atol=2.e-12,rtol=0.)
        path = target/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,knots=knots,ids=ids,ends=ends,names=MODES)
        files[path.name] = prior.digest(path)
        count += len(ids)
        print(site,len(ids),flush=True)
    prior.check(count==107323 and program(root)==lock,'Incomplete issue')
    return prior.write(target/'issued.json',dict(study=1020,lock=lock,plan=PLAN,training=twin.sources.PIN,
               files=files,sites=prior.SITES,names=MODES,fits=pins,steps=STEPS,torch=str(torch.__version__),
               numpy=np.__version__))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(sys.argv[1])
    print(issue(output,sys.argv[3:]) if sys.argv[2]=='issue' else train(output,int(sys.argv[2])))
