"""971. Apply study 964 population shifts to the joint 959 estimator."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import systems_protein_twins as twin
from scripts.systems_protein_mixtures import select
from scripts.systems_protein_twins import prior, ranks

PLAN = '02b656038d9f78c68133c47f571594c677250d0241dae45fe5ec9dc0a1053572'
SEEDS = (5964,6964,7964)
MODES = ('shift','natural','permuted')
STEPS = 4000
NAMES = ['resampling971/'+str(k) for k in (*SEEDS,'prior','displaced','natural','permuted','shift')]


def step(model,x,y,rng,mode):
    """Use one panel. Keep query labels outside the reference regression."""
    rows = np.arange(6)[:,None],select(torch.from_numpy(y),rng,mode)
    labels = torch.from_numpy(y[rows])
    visible = twin.features(torch.from_numpy(x[rows]))
    final,start = model(visible,labels[:,:128])
    target = ranks(labels[:,128:])
    return torch.stack([(final-target).square().mean(),.15*(start-target).square().mean()])


def fit(bank,seed,mode,steps=STEPS):
    torch.manual_seed(seed)
    stream = np.random.default_rng(seed)
    augmentation = np.random.default_rng(seed+10000)
    model = twin.Twins()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00012)
    trace = []
    for _ in range(steps):
        x,y = twin.draw(stream,bank)
        optimizer.zero_grad(set_to_none=True)
        loss = step(model,x,y,augmentation,mode)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(loss.detach().tolist())
    return model.eval(),np.asarray(trace)


def forecasts(nets,z,ref,ends):
    # Project each seed before averaging, including both controls.
    shifted = np.stack([twin.infer(nets[s,'shift'],z,ref,ends) for s in SEEDS])
    full,start,rotated = shifted.mean(0)
    def average(mode):
        return np.mean([twin.infer(nets[s,mode],z,ref,ends)[0] for s in SEEDS],axis=0)
    return np.stack([*shifted[:,0],start,rotated,average('natural'),average('permuted'),full])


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


def issue(root,pins):
    lock = twin.program(root)
    nets,files = {},{}
    for seed,pin in zip(SEEDS,pins,strict=True):
        note = prior.read(prior.checked(root/f'fit{seed}.json',pin))
        prior.check(note['lock']==lock and note['seed']==seed and note['training']==twin.sources.PIN
                    and note['plan']==PLAN and note['steps']==STEPS,'Changed weights')
        for mode in MODES:
            name = f'weights{seed}_{mode}.npz'
            net = twin.Twins().eval()
            with np.load(prior.checked(root/name,note['files'][name])) as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
                prior.check(f['trace'].shape==(STEPS,2) and np.isfinite(f['trace']).all(),'Training trace')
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
    print(prior.write(root/'issued.json',dict(study=971,lock=lock,plan=PLAN,training=twin.sources.PIN,
               files=files,sites=prior.SITES,names=NAMES,fits=pins,steps=STEPS,torch=str(torch.__version__),
               numpy=np.__version__)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(sys.argv[1])
    prior.checked(prior.REPO/'docs/systems_protein_resampling_plan.md',PLAN)
    if sys.argv[2]=='issue':
        issue(output,sys.argv[3:])
    else:
        train(output,int(sys.argv[2]))
