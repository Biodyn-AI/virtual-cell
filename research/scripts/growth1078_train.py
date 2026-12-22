"""1078. Pretrain symmetric dose-surface predictors with separate assay readouts."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from scripts import growth1052 as records
from scripts.growth1078_source import digest,write

PLAN = 'ee4363a31d15820025f55c9b42e05b5252c4ee35ed344c14a9c7dbbaf230efd6'
SOURCE = 'ac506a822425f87fe322129414a596a8a91e8608cd064c54ad41ad45f6a0df20'
SEEDS = (1078,2078,3078)
ARMS = ('transfer','shuffled','scratch')


def checked(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Checksum failed for {path}')
    return path


def lock(root,stage,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    checked(Path('docs/growth1078_plan.md'),PLAN)
    for line in checked(root/(stage+'.sha256'),pin).read_text().splitlines():
        h,name = line.split('  ',1)
        checked(root/'repo'/name,h)
        checked(Path(name),h)


def fractional(profile):
    single = profile[:,:6]
    a,b = single[:,:3,None],single[:,None,3:]
    low = np.minimum(a,b)
    independent = np.where(low<0,low,np.minimum(a,1.)*np.minimum(b,1.))
    return np.arcsinh((1.-single)/.25),np.arcsinh((profile[:,6:]-independent.reshape(-1,9))/.15)


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.heads = nn.ModuleList(nn.Linear(48,9) for _ in range(3))

    def forward(self,x,k):
        both = self.heads[k](self.body(torch.cat([x,x.roll(3,1)])))
        a,b = both.chunk(2)
        return .5*(a+b.reshape(-1,3,3).transpose(1,2).reshape(-1,9))


def fresh(seed):
    torch.manual_seed(seed)
    return Surface()


def optimize(net,groups,target,seed,steps):
    optimizer = torch.optim.AdamW([dict(params=net.body.parameters(),lr=.0006 if target else .003),
                                   dict(params=net.heads.parameters())],lr=.003,weight_decay=.01)
    rng = np.random.default_rng(seed+10000*target)
    trace = []
    for _ in range(steps):
        j = rng.integers(2)
        x,y = groups[j]
        ix = rng.integers(len(x),size=320)
        pred = net(x[ix],2 if target else j)
        loss = nn.functional.smooth_l1_loss(pred,y[ix],beta=.3)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
    return np.array(trace)


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def training(root):
    report = json.loads(checked(root/'source.json',SOURCE).read_text())
    with np.load(checked(root/'merck.npz',report['output'])) as f:
        ids = f['groups']
        x = f['profiles']
    assert len({a.tobytes() for a in x[:,:,6:]})==len(ids)
    primary = ids[:,0]!='3'
    x,ids = x[primary],ids[primary]
    assert len(np.unique(ids[:,1:],axis=0))==len(x)
    _,key = np.unique(ids[:,2:],axis=0,return_inverse=True)
    test = np.repeat(key%5==0,4)
    channels = [fractional(x[:,:,:,k].reshape(-1,15)) for k in range(2)]
    train = [(tensor(a[~test]),tensor(b[~test])) for a,b in channels]
    val = [(tensor(a[test]),tensor(b[test])) for a,b in channels]
    donors = []
    for site in ('FF','FG'):
        packet = records.packet(site,'development')
        assert not np.intersect1d(packet['support'],packet['ids']).size
        d = packet['donor']
        donors.append((tensor(d[:,:6]),tensor(d[:,6:])))
    counts = dict(train_windows=int(sum(~test)),check_windows=int(sum(test)),
                  check_pairs=len(np.unique(key[key%5==0])),donors=[len(a) for a,b in donors])
    return train,val,donors,counts


def predict(net,x,k=2):
    with torch.no_grad():
        return np.vstack([net(tensor(x[i:i+4096]),k).numpy() for i in range(0,len(x),4096)])


def run(root,pin):
    lock(root,'train',pin)
    torch.set_num_threads(1)
    train,val,donors,counts = training(root)
    folder = root/'models'
    folder.mkdir()
    files,quality = {},{}
    for seed in SEEDS:
        rng = np.random.default_rng(seed+1078)
        shuffled = [(x,y[rng.permutation(len(y))]) for x,y in train]
        for arm in ARMS:
            net = fresh(seed)
            name = f'{arm}{seed}.npz'
            source_loss = np.empty(0)
            if arm!='scratch':
                source_loss = optimize(net,train if arm=='transfer' else shuffled,False,seed,1200)
            source = {'pre_'+k:v.detach().numpy().copy() for k,v in net.state_dict().items()}
            quality[name] = [[float(np.mean(abs(predict(net,x,k)-y.numpy()))),float(y.abs().mean())]
                             for k,(x,y) in enumerate(val)]
            target_loss = optimize(net,donors,True,seed,800)
            assert np.isfinite(target_loss).all() and np.isfinite(source_loss).all()
            with (folder/name).open('xb') as f:
                np.savez(f,**source,**{k:v.numpy() for k,v in net.state_dict().items()},
                         source_loss=source_loss,target_loss=target_loss)
            files[name] = digest(folder/name)
            print(name,quality[name],target_loss[-50:].mean(),flush=True)
    write(root/'training.json',dict(study=1078,plan=PLAN,source=SOURCE,lock=pin,donor=records.PRIOR,
                                    files=files,counts=counts,source_errors=quality))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
