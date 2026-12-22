"""943. Learn a monotone log-count scale from references, leaving out 32 cells at a time."""
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import systems_cd4_precision as precision
from scripts import systems_cd4_precision_score as transfer
from scripts.systems_cd4_feedback import inputs,check,projected,SITES


PLAN = 'f8d7e021931a53730c383f2b1444976d9b73adcd29102e7a045e66e915139fbe'
PAIRS = ["ab196e44f38607d74cf55eadeabc3b5ea592f04762af110f7d9c53c80a3a2d4c","353cbf499dd8f950dd49f3543c431f8b7394273bae06dfd183e64b11d3853c34","d010a1a369fb46ac54e52e64dfe3ce1d6c119c5e7625e42e8f89701e04caf7cd"]
NAMES = ['scale943/'+k for k in ('raw','single','rotated','half')]+['scale943']


def knots(z):
    log = z[:,:128,12:18].reshape(-1,6).double().numpy()*3.
    return np.array([np.median(t[t>0]) if np.any(t>0) else 1. for t in log.T])


def transform(z,ends,knot,theta):
    # Monotonicity preserves rank, tie structure and zero indicators.
    log = z[:,:,12:18]*3.
    low = torch.minimum(log,log.new_tensor(knot))
    a,b = log.new_tensor(np.exp(.25*np.asarray(theta).reshape(2,6)))
    mapped = low*a+(log-low)*b
    lengths = torch.as_tensor(np.diff(np.r_[0,ends])+128)
    mask = torch.arange(z.size(1))[None,:]<lengths[:,None]
    avg = mapped.sum(1,keepdim=True)/lengths[:,None,None]
    centered = (mapped-avg)*mask[:,:,None]
    spread = (centered.square().sum(1,keepdim=True)/lengths[:,None,None]).sqrt()
    adapted = z.clone()
    adapted[:,:,6:12] = (centered/spread.clamp_min(.15)).clamp(-4.,4.)
    adapted[:,:,12:18] = mapped/3.
    adapted[:,:,24:] = mapped-mapped[:,:,1:5].mean(2,keepdim=True)
    return adapted


def hidden(models,z,y,order):
    """The last 32 visible profiles in each roll carry no labels into the network."""
    people = np.arange(len(order))[:,None]
    blocks = []
    for split in range(4):
        rows = np.roll(order,-32*(split+1),axis=1)
        features = z[people,rows]
        labels = y[people,rows[:,:96]]
        values = torch.stack([model(features,labels,'full')[0][:,:,0] for model in models])
        rank = values.double().mean(0)
        blocks.append(rank-rank.mean(1,keepdim=True))
    return torch.stack(blocks,1).numpy()


def solve(design,target,shared):
    if shared:
        design = design[:,:6]+design[:,6:]
    lhs = design.T@design+.20*np.eye(design.shape[1])
    coef = np.linalg.solve(lhs,design.T@target).clip(-2.,2.)
    return np.tile(coef,2) if shared else coef


def calibrate(models,z,y,ends,index):
    rng = np.random.default_rng([943,index])
    order = np.stack([rng.permutation(128) for _ in range(len(y))])
    hidden_y = y[np.arange(len(y))[:,None],order].reshape(-1,32,1)
    target = precision.shared.ranks(hidden_y).numpy().reshape(len(y),4,32)-.5
    knot = knots(z)
    initial = hidden(models,z,y,order)
    def predict(theta):
        return hidden(models,transform(z,ends,knot,theta),y,order)
    directions = [(predict(step)-predict(-step))/.04 for step in np.eye(12)*.02]
    design = np.stack(directions,-1).reshape(-1,12)
    residual = (target-initial).ravel()
    rotated = (np.roll(target,1,axis=2)-initial).ravel()
    coef = np.stack([solve(design,residual,True),solve(design,rotated,False),
                     solve(design,residual,False)])
    return dict(order=order,knot=knot,initial=initial,design=design,coef=coef)


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_scale_plan.md',PLAN)
    return precision.program(root)


@torch.no_grad()
def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    network = root.parent/'2026-12-19-systems-cd4-precision'
    previous = root.parent/'2026-12-19-systems-cd4-precision-score'
    forecasts = transfer.load_neural(root)
    receipt = inputs.read(network/'issued.json',transfer.ISSUED)
    models = []
    for seed in precision.SEEDS:
        key = f'weights{seed}_full.npz'
        net = precision.Precision().eval()
        with np.load(inputs.checked(network/key,receipt['files'][key])) as f:
            net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
        models.append(net)
    files = {}
    for i,site in enumerate(SITES):
        z,y,ends = precision.earlier.evaluation(site)
        key = site+'.npz'
        pair = inputs.read(previous/f'pair{i//2}.json',PAIRS[i//2])
        check(site in pair['test'] and site not in pair['train'],'Training pair')
        with np.load(inputs.checked(previous/key,pair['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            check(f['names'][-1]=='precision942','Anchor')
            anchor = f['pred'][:,-1]
        baseline = forecasts[site][0][:,-1]
        np.testing.assert_equal(forecasts[site][1],ends)
        fit = calibrate(models,z,y,ends,i)
        estimates = []
        for coef in fit['coef']:
            example = transform(z,ends,fit['knot'],coef),y,ends
            estimates.append(np.mean([precision.infer(model,example,'full')[0][:,0]
                                      for model in models],0))
        single,rotated,adapted = estimates
        shifted = np.column_stack([adapted,anchor+(single-baseline),anchor+(rotated-baseline),
                                   anchor+.5*(adapted-baseline),anchor+(adapted-baseline)])
        pred = projected(shifted,ends)
        check(np.isfinite(pred).all() and len(NAMES)==pred.shape[1],'Invalid forecasts')
        with (root/key).open('xb') as f:
            np.savez(f,**fit,adapted=np.stack(estimates),pred=pred,names=NAMES,ends=ends)
        files[key] = inputs.sha(root/key)
        print(site,files[key],flush=True)
    check(lock==program(root),'Changed program')
    print(inputs.write(root/'issued.json',dict(study=943,plan=PLAN,lock=lock,
          network=transfer.ISSUED,pairs=PAIRS,files=files,names=NAMES)),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
