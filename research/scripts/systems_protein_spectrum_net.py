"""1013. Estimate a query's joint rank distribution through sine and cosine moments."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn

from scripts import systems_protein_twins as twin
from scripts.systems_protein_mixtures import select
from scripts.systems_protein_twins import prior, ranks

PLAN = '1e8ad12bd46d6068afcecd6dc34593cdbeb0bb29301a1fb1e11e91a50070588c'
SEEDS = (5013,6013)
MODES = ('joint','axis','no_aux','none')
DIRECT = (*MODES,'cycle')
STEPS = 3200


def program(root):
    prior.checked(prior.REPO/'docs/systems_protein_spectrum_plan.md',PLAN)
    return twin.program(root)


def frequencies(mode):
    rng = np.random.default_rng(1013)
    blocks = []
    for frequency in (.5,1.,2.,3.):
        q = np.eye(6) if mode=='axis' else np.linalg.qr(rng.normal(size=(6,6)))[0]
        blocks.append(q*(np.pi*frequency))
    return torch.tensor(np.hstack(blocks),dtype=torch.float32)


def encode(centered,w):
    phases = centered@w
    return torch.cat([phases.sin(),phases.cos()],dim=-1)


def displace(centered):
    return torch.stack([x.roll(j+1,1) for j,x in enumerate(centered.unbind(-1))],-1)


class Network(nn.Module):
    def __init__(self,mode):
        super().__init__()
        prior.check(mode in MODES,'Unknown network')
        self.mode = mode
        self.register_buffer('w',frequencies(mode))
        self.encode = nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.initial = nn.Linear(48,6)
        self.basis = nn.Linear(48,24)
        self.decode = nn.Sequential(nn.Linear(180,64),nn.SiLU())
        self.rank = nn.Linear(64,6)
        self.wave = nn.Linear(64,48)

    def forward(self,z,references,lengths=None,cycle=False):
        prior.check(references.shape==(len(z),128,6),'Paired examples only')
        hidden = self.encode(z)
        start = self.initial(hidden)
        basis = self.basis(hidden).tanh()
        basis = basis-basis[:,:128].mean(1,keepdim=True)
        measured = ranks(references)-.5
        errors = measured-start[:,:128]
        wave = encode(displace(measured) if cycle else measured,self.w)
        if self.mode=='none':
            wave = torch.zeros_like(wave)
        target = torch.cat([errors,errors.abs(),references>0,wave],2)
        mean = target.mean(1,keepdim=True)
        adjust = twin.update(basis[:,:128],basis[:,128:],target-mean)
        query = self.decode(torch.cat([hidden[:,128:],adjust,mean.expand_as(adjust)],2))
        baseline = start[:,128:]
        result = baseline+adjust[:,:,:6]+self.rank(query)
        forecast = mean[:,:,18:]+adjust[:,:,18:]+self.wave(query)
        return twin.center(result,lengths)+.5,twin.center(baseline,lengths)+.5,forecast


def step(model,x,y,rng):
    # All selection on complete outcomes is restricted to training specimens.
    indices = np.arange(6)[:,None],select(torch.from_numpy(y),rng,'shift')
    labels = torch.from_numpy(y[indices])
    visible = twin.features(torch.from_numpy(x[indices]))
    prediction,initial,waves = model(visible,labels[:,:128])
    target = ranks(labels[:,128:])
    auxiliary = (waves-encode(target-.5,model.w)).square().mean()
    return torch.stack([(prediction-target).square().mean(),.15*(initial-target).square().mean(),
                        (.06 if model.mode in ('joint','axis') else 0.)*auxiliary])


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
    length = torch.from_numpy(np.diff(np.r_[0,ends]))
    by_seed = []
    for seed in SEEDS:
        variants = []
        for mode in DIRECT:
            net = nets[seed,'joint' if mode=='cycle' else mode]
            predictions = net(z,ref,length,cycle=mode=='cycle')[0].numpy()
            variants.append(np.vstack([twin.project(p[:n]) for p,n in zip(predictions,length,strict=True)]))
        by_seed.append(variants)
    return np.stack(by_seed)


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
        pred = estimates(nets,z,ref,ends)
        prior.check(pred.shape==(2,5,len(ids),6) and np.isfinite(pred).all(),'Predictions')
        for group in np.split(pred,ends[:-1],axis=2):
            np.testing.assert_allclose(group.mean(2),.5,atol=2.e-12,rtol=0.)
        path = target/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,ids=ids,ends=ends,names=DIRECT)
        files[path.name] = prior.digest(path)
        count += len(ids)
        print(site,len(ids),flush=True)
    prior.check(count==107323 and program(root)==lock,'Incomplete issue')
    return prior.write(target/'issued.json',dict(study=1013,lock=lock,plan=PLAN,training=twin.sources.PIN,
               files=files,sites=prior.SITES,names=DIRECT,fits=pins,steps=STEPS,torch=str(torch.__version__),
               numpy=np.__version__))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(sys.argv[1])
    print(issue(output,sys.argv[3:]) if sys.argv[2]=='issue' else train(output,int(sys.argv[2])))
