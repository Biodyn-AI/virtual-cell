"""1078 forecast replay by finite differences and weighted stationarity checks."""
import json
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import numpy as np
import torch
from scripts import growth1078_issue as fit
from scripts import growth1071_replay as earlier


@torch.no_grad()
def network(model,x,k):
    # Evaluate each orientation in a separate pass through the learned layers.
    a = torch.tensor(x,dtype=torch.float32)
    y = [model.heads[k](model.body(z)).reshape(-1,3,3).numpy() for z in (a,a[:,[3,4,5,0,1,2]])]
    return ((y[0]+y[1].transpose(0,2,1))*.5).reshape(-1,9)


def law(nets,x,arm):
    return np.vstack([np.mean([network(net,x[i:i+4096],0 if arm=='viability' else 2) for net in nets[arm]],
                               axis=0,dtype=float) for i in range(0,len(x),4096)])


@torch.no_grad()
def secants(models,packet,expected):
    rows = []
    eps = 2.e-5
    for j in range(0,len(packet['query']),128):
        q = torch.from_numpy(packet['query'][j:j+128])
        block = packet['indices'][j:j+128]
        observed,initial = packet['donor'][block],expected[block]
        def call(t):
            x = observed.copy()
            x[...,6:] = (1-t)*initial+t*observed[...,6:]
            z = torch.from_numpy(x)
            y = [net(q,z,torch.from_numpy(block>=0),'full').numpy() for net in models]
            return 10*np.mean(y,0)
        rows.append(np.column_stack([call(0.),call(1.),(call(eps)-call(-eps))/(2*eps),
                                     (call(1.+eps)-call(1.-eps))/(2*eps)]))
    return np.vstack(rows)


def rebuild(p,expected,surface):
    x = p['query']
    cols = [earlier.canonical(x),surface]
    for ids in np.moveaxis(p['indices'],1,0):
        mask = ids!=-1
        support = np.maximum(1,mask.sum(1))
        block = p['donor'][ids]
        delta = (block[:,:,6:]-expected[ids])*mask[:,:,None]
        pred = delta[:,:,4].sum(1)/support
        std = np.sqrt((mask*(delta[:,:,4]-pred[:,None])**2).sum(1)/support)
        dist = np.square(block[:,:,:6]-x[:,None,:6]).sum(2)/6
        w = np.exp(-2.*np.clip(dist,0,20))*mask
        local = (w*delta.sum(2)).sum(1)/np.maximum(1.e-30,w.sum(1))/9
        cols.append(np.column_stack([mask.any(1),pred,std,delta.sum((1,2))/support/9,local]))
    return np.column_stack(cols)


def polynomial(x):
    return np.column_stack([np.ones(len(x)),x,*[a*b for a,b in combinations_with_replacement(x.T,2)]])


def check_fit(rows,y,dev,held,nets,arm,f):
    def design(p):
        return rebuild(p,law(nets,p['donor'][:,:6],arm),law(nets,earlier.canonical(p['query'])[:,:6],arm))
    x = design(dev)
    mu,sigma = x.mean(0),x.std(0).clip(min=.1)
    np.testing.assert_allclose(mu,f[arm+'_center'],atol=2.e-7,rtol=0.)
    np.testing.assert_allclose(sigma,f[arm+'_scale'],atol=2.e-7,rtol=0.)
    a = ((x-mu)/sigma).clip(-4,4)
    b = f[arm+'_beta']
    _,group,size = np.unique(rows.pair.to_numpy(),return_inverse=True,return_counts=True)
    wt = len(x)/len(size)/size[group]
    y = y.clip(-20,20)
    # Verify the optimality equation at every step, without rebuilding a Gram matrix.
    penalties = np.r_[50.,np.full(50,500.),np.full(1275,5000.)]
    gradient = b*penalties
    for i in range(0,len(x),512):
        sl = slice(i,i+512)
        u = polynomial(a[sl])
        residual = u@b.T-y[sl,None]
        mass = wt[sl,None]*np.column_stack([np.ones(len(u)),6./np.maximum(6.,abs(residual[:,:3]))])
        gradient += (mass*residual).T@u
    stationarity = float(abs(gradient).max()/len(x))
    assert stationarity<2.e-5,stationarity
    x = ((design(held)-mu)/sigma).clip(-4,4)
    delta = np.concatenate([polynomial(x[i:i+512])@b[-1] for i in range(0,len(x),512)])
    return delta.clip(-6,6),stationarity


def verify(root,pin):
    torch.set_num_threads(1)
    proof = json.loads(fit.checked(root/'issued.json',pin).read_text())
    fit.lock(root,'issue',proof['lock'])
    nets,models = fit.models(root)
    checks = {}
    for site,rows,test,y in fit.archive.calibration():
        d,h = [fit.records.packet(site,p) for p in ('development','held')]
        file = site+'.npz'
        with np.load(fit.checked(root/file,proof['files'][file])) as f:
            np.testing.assert_array_equal(f['ids'],test.center)
            np.testing.assert_array_equal(f['names'],fit.NAMES)
            a = []
            for arm in ('transfer','scratch','shuffled','viability'):
                e = law(nets,h['donor'][:,:6],arm)
                a.append(secants(models,h,e))
            stats = np.stack(a)
            gap = float(abs(stats-f['stats']).max())
            assert gap<1.e-5,gap
            start = 100.-25.*np.sinh(h['query'][:,10])
            np.testing.assert_allclose(start,f['reference'],atol=1.e-10,rtol=0.)
            full,ga = check_fit(rows,y,d,h,nets,'transfer',f)
            without,gb = check_fit(rows,y,d,h,nets,'scratch',f)
            calibrated,scratch = full+start,without+start
            u,zero,history,_ = fit.earlier(site,h['ids'])
            np.testing.assert_array_equal(history,f['history'])
            spread = (stats[:,:,2]+3.*stats[:,:,3])/4.
            direct = u+spread
            pred = np.column_stack([direct[1],direct[2],zero,direct[3],u+spread[0]/2,u+1.5*spread[0],
                   u+stats[0,:,2],u+stats[0,:,3],calibrated,scratch,(9*direct[0]+calibrated)/10,
                   (9*direct[1]+scratch)/10,u+stats[0,:,1]-stats[0,:,0],direct[0]])
            g = float(abs(pred-f['values']).max())
            assert g<2.e-5,g
            checks[site] = dict(path_gap=gap,stationarity=max(ga,gb),prediction_gap=g)
            print(site,checks[site],flush=True)
    fit.write(root/'replay.json',dict(study=1078,issued=pin,sites=checks))


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
