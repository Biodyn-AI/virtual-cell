"""Additional bounded conditional calibration using development predictions only."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from scripts import growth1087 as fit

PIN = 'f700df64d7d03625c5cf178520839888e707c935c1db6def130a53f8cc75e7fa'
ARMS = ['gate','correction','half','conditional']
SEEDS = (1087,2087,3087)


def design(x,p,w):
    start = p@w
    return np.column_stack([x[:,:6],((x[:,6:]-75.)/50.).clip(-4,4),
                            ((start-75.)/50.).clip(-4,4),((p-start[:,None])/10.).clip(-4,4)])


def decode(p,z,w):
    mix = (z[:,:5]+torch.log(.9*w+.02)).softmax(1)
    gate = (p*mix).sum(1)
    start = p@w
    adjustment = 10.*z[:,5].tanh()
    full = (gate+adjustment).clamp(-100.,200.)
    return torch.stack([gate,start+adjustment,(start+full)/2.,full],1).clamp(-100.,200.)


def issue(root,pin):
    torch.set_num_threads(1)
    fit.lock(root,'conditional',pin)
    proof = json.loads(fit.checked(root/'issued.json',PIN).read_text())
    fit.lock(root,'issue',proof['lock'])
    folder = root/'conditional'
    folder.mkdir()
    h,q,_ = fit.read()
    with np.load(fit.checked(root/'predictions.npz',proof['files']['predictions.npz'])) as f:
        np.testing.assert_array_equal(h.center,f['development'])
        np.testing.assert_array_equal(q.center,f['ids'])
        base,w = f['oof'],f['weights'][0]
    forecasts = []
    for k in range(3):
        name = f'models/fold{k}.npz'
        with np.load(fit.checked(root/name,proof['files'][name])) as f:
            forecasts.append(f['predictions'][-len(q):])
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32)
    train,test = [fit.features(r[fit.SINGLES].to_numpy(dtype=float)) for r in (h,q)]
    a,b = tensor(design(train,base,w)),tensor(base)
    x,p = tensor(np.vstack([design(test,z,w) for z in forecasts])),tensor(np.vstack(forecasts))
    y,weights = tensor(h.response.to_numpy(float)),tensor(w)
    start = b@weights
    draws = fit.balance(h)
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,6))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
        schedule = np.random.default_rng(seed).choice(len(a),size=(1600,512),p=draws)
        trace = []
        for j,r in enumerate(schedule):
            if j==1200:
                opt.param_groups[0]['lr'] = .0004
            output = decode(b[r],model(a[r]),weights)[:,-1]
            loss = nn.functional.smooth_l1_loss(output,y[r],beta=2.)+.01*(output-start[r]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            trace.append(loss.item())
        np.savez(folder/f'weights{seed}.npz',trace=trace,**{j:v.numpy() for j,v in model.state_dict().items()})
        with torch.no_grad():
            results.append(decode(p,model(x),weights).numpy().reshape(3,len(q),4))
    values = np.mean(results,axis=(0,1),dtype=float)
    assert np.isfinite(values).all() and values.min()>=-100 and values.max()<=200
    np.savez(folder/'predictions.npz',ids=q.center.to_numpy(),values=values)
    files = {f.name:fit.digest(f) for f in sorted(folder.glob('*.npz'))}
    fit.write(folder/'issued.json',dict(study=1087,parent=PIN,lock=pin,names=ARMS,files=files))


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
