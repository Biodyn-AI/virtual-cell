"""959. Estimate six protein midranks using repeat measurements in training only."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import five_expected_rank_run as prior
from scripts import systems_cd4_sources as sources
from scripts.systems_cd4_marginal import update
from scripts.systems_cd4_shared import features as visible_features, ranks
from scripts.repeat_percentile_projection import project


PLAN = '988ce26973ca2fba31795184add4b0cb0d97deac16a33b70c3eafd92e61643d7'
SEEDS = (5959,6959,7959)
FITS = ('full','single','shuffled')
STEPS = 3200
NAMES = ['twins959/'+str(k) for k in (*SEEDS,'initial','displaced','single','shuffled','full')]


def load():
    with np.load(prior.checked(sources.BANK,sources.PIN)) as samples:
        x,y = samples['x'],samples['y']
        source,owners,mass = samples['source'],samples['owners'],samples['mass']
        np.testing.assert_allclose(np.bincount(owners,weights=samples['weights']),mass,rtol=1.e-12)
    bank = []
    for lab in np.unique(source):
        ids = np.unique(owners[source==lab])
        groups = [np.flatnonzero(owners==i) for i in ids]
        prior.check(min(map(len,groups))>=3 and all(np.all(source[g]==lab) for g in groups),'Blocks')
        bank.append((ids,mass[ids]/mass[ids].sum(),groups))
    prior.check(len(bank)==9 and sum(len(r[0]) for r in bank)==327,'Changed sources')
    return x,y,bank


def draw(rng,training):
    x,y,bank = training
    owners,weights,blocks = bank[rng.integers(len(bank))]
    selected = rng.choice(len(owners),6,replace=False,p=weights)
    rows = []
    for i in selected:
        chosen = rng.choice(blocks[i],3,replace=False)
        order = rng.permutation(768)
        rows.append(256*chosen[order//256]+order%256)
    positions = np.stack(rows)
    return x.reshape(-1,5)[positions].astype(np.float32),y.reshape(-1,6)[positions].astype(np.float32)


def features(x):
    logs = x.log1p()
    return torch.cat([visible_features(x),logs-logs.mean(2,keepdim=True)],2)


def center(x,lengths=None):
    if lengths is None:
        return x-x.mean(1,keepdim=True)
    mask = torch.arange(x.size(1),device=x.device)[None,:]<lengths[:,None]
    return x-(x*mask[:,:,None]).sum(1,keepdim=True)/lengths[:,None,None]


class Twins(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.initial = nn.Linear(48,6)
        self.basis = nn.Linear(48,24)
        self.decoder = nn.Sequential(nn.Linear(48+36,48),nn.SiLU(),nn.Linear(48,6))

    def forward(self,z,references,lengths=None):
        n = references.size(1)
        hidden = self.encode(z)
        initial = self.initial(hidden)
        basis = self.basis(hidden).tanh()
        basis = basis-basis[:,:n].mean(1,keepdim=True)
        error = ranks(references)-.5-initial[:,:n]
        target = torch.cat([error,error.abs(),references>0],2)
        mean = target.mean(1,keepdim=True)
        adjustment = update(basis[:,:n],basis[:,n:],target-mean)
        information = torch.cat([hidden[:,n:],adjustment,mean.expand_as(adjustment)],2)
        start = initial[:,n:]
        final = start+adjustment[:,:,:6]+self.decoder(information)
        return center(final,lengths)+.5,center(start,lengths)+.5


def consistency(a,b,mode):
    if mode=='single':
        return a.new_zeros(())
    if mode=='shuffled':
        b = b.roll(1,0)
    prior.check(mode in ('full','shuffled'),'Unknown loss')
    return (a-b).square().mean()


def train_step(net,x,y,mode):
    target = ranks(y[:,256:])
    # Two distinct regression problems. Neither branch can use the other panel's labels.
    outputs = [net(features(torch.cat([x[:,j:j+128],x[:,256:]],1)),y[:,j:j+128]) for j in (0,128)]
    mse = torch.stack([(p-target).square().mean() for p,_ in outputs]).mean()
    start = torch.stack([(a-target).square().mean() for _,a in outputs]).mean()
    penalty = consistency(*(p-a for p,a in outputs),mode)
    return torch.stack([mse,.15*start,.25*penalty])


def fit(training,seed,mode,steps=STEPS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Twins()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00012)
    trace = []
    for _ in range(steps):
        x,y = draw(rng,training)
        optimizer.zero_grad(set_to_none=True)
        losses = train_step(net,torch.from_numpy(x),torch.from_numpy(y),mode)
        losses.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(losses.detach().tolist())
    return net.eval(),np.asarray(trace)


@torch.no_grad()
def infer(model,z,y,ends):
    length = torch.from_numpy(np.diff(np.r_[0,ends]))
    full,start = model(z,y,length)
    shifted,_ = model(z,y.roll(1,1),length)
    return np.stack([np.vstack([project(r[:n]) for r,n in zip(a.numpy(),length,strict=True)])
                     for a in (full,start,shifted)])


def program(root):
    path = root/'program.sha256'
    for row in path.read_text().splitlines():
        pin,name = row.split('  ')
        prior.checked(root/'repo'/name,pin)
        prior.checked(prior.REPO/name,pin)
    prior.checked(prior.REPO/'docs/systems_protein_twins_plan.md',PLAN)
    return prior.digest(path)


def training(root,seed):
    lock = program(root)
    prior.check(seed in SEEDS,'Seed')
    bank = load()
    files = {}
    started = time.monotonic()
    for mode in FITS:
        model,trace = fit(bank,seed,mode)
        path = root/f'weights{seed}_{mode}.npz'
        with path.open('xb') as f:
            np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
        files[path.name] = prior.digest(path)
        print(seed,mode,round(time.monotonic()-started,2),flush=True)
    prior.check(program(root)==lock,'Training source changed')
    record = dict(seed=seed,files=files,plan=PLAN,lock=lock,training=sources.PIN,steps=STEPS)
    print(prior.write(root/f'fit{seed}.json',record),flush=True)


def example(people):
    cells,visible,paired = [],[],[]
    for key,pin in people.items():
        path = prior.checked(prior.BANK/'inputs'/(key+'.npz'),pin)
        with np.load(path) as f:
            prior.check(not np.intersect1d(f['reference_ids'],f['ids']).size,'Duplicate cell')
            x = torch.tensor(np.vstack([f['x'],f['query']]),dtype=torch.float32)
            visible.append(features(x[None])[0])
            paired.append(f['y'])
            cells.append(f['ids'])
    z = nn.utils.rnn.pad_sequence(visible,batch_first=True)
    return np.concatenate(cells),z,torch.tensor(np.stack(paired),dtype=torch.float32),np.cumsum(list(map(len,cells)))


def issue(root,pins):
    lock = program(root)
    trained = {}
    files = {}
    for seed,pin in zip(SEEDS,pins,strict=True):
        note = prior.read(prior.checked(root/f'fit{seed}.json',pin))
        prior.check(note['lock']==lock and note['seed']==seed and note['training']==sources.PIN
                    and note['plan']==PLAN and note['steps']==STEPS,'Changed weights')
        for mode in FITS:
            name = f'weights{seed}_{mode}.npz'
            net = Twins().eval()
            with np.load(prior.checked(root/name,note['files'][name])) as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
                prior.check(f['trace'].shape==(STEPS,3) and np.isfinite(f['trace']).all(),'Training trace')
            trained[seed,mode] = net
            files[name] = note['files'][name]
    manifest = prior.read(prior.checked(prior.BANK/'manifest.json',prior.MANIFEST))
    prior.check(list(manifest['sites'])==prior.SITES and manifest['targets']==prior.TARGETS,'Changed labels')
    count = 0
    for site,people in manifest['sites'].items():
        ids,z,y,ends = example(people)
        panels = {m:np.stack([infer(trained[s,m],z,y,ends) for s in SEEDS]) for m in FITS}
        full,start,shifted = panels['full'].mean(0)
        pred = np.stack([*panels['full'][:,0],start,shifted,panels['single'][:,0].mean(0),
                         panels['shuffled'][:,0].mean(0),full])
        prior.check(pred.shape==(len(NAMES),len(ids),6) and np.isfinite(pred).all(),'Predictions')
        for group in np.split(pred,ends[:-1],axis=1):
            np.testing.assert_allclose(group.mean(1),.5,atol=2.e-12,rtol=0.)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,ids=ids,ends=ends,names=NAMES)
        files[path.name] = prior.digest(path)
        count += len(ids)
        print(site,len(ids),flush=True)
    prior.check(count==107323 and program(root)==lock,'Incomplete issue')
    record = dict(study=959,lock=lock,plan=PLAN,training=sources.PIN,test=prior.SITES,names=NAMES,
                  files=files,fits=pins,steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(prior.write(root/'issued.json',record),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(sys.argv[1])
    if sys.argv[2]=='issue':
        issue(output,sys.argv[3:])
    else:
        training(output,int(sys.argv[2]))
