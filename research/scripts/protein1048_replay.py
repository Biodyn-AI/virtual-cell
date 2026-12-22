"""1048. Reproduce saved updates and reconstruct forecasts in NumPy float64."""
import copy
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
import torch

from scripts import protein1048_issue as issue
from scripts import protein1041_replay as earlier
from scripts.five_expected_rank_run import checked,read,write

LOCK = 'c7be22f73cdf10aa5496508d4bb7f0e066ca4be02e86d7078db7d2fe061ea566'


def channels(v):
    x = np.log1p(v.astype(float))
    lo,hi = (rankdata(v,axis=0,method=m) for m in ['min','max'])
    parts = [x/3,((x-x.mean(0))/np.maximum(.15,x.std(0))).clip(-4,4),
             1.5*((lo+hi-1)/len(v)-1),(hi-lo+1)/len(v),
             x-x.mean(1,keepdims=True),np.ones_like(x)]
    return np.hstack([np.pad(p,[(0,0),(0,6)]) for p in parts])


def recover(weights,ref,queries):
    """Process each true query length separately and accumulate normal equations."""
    def layer(x,key,nonlinear=False):
        a = x@weights[key+'.weight'].astype(float).T+weights[key+'.bias']
        return a*expit(a) if nonlinear else a
    blocks = []
    rhs = np.zeros((32,33))
    gram = 3.*np.eye(32)
    for r,q in zip(ref,queries,strict=True):
        x = channels(np.vstack([r[:,:5],q]))
        h = layer(layer(x,'encode.0',True),'encode.2',True)
        start = layer(h,'prior')
        f = np.tanh(layer(h,'shared'))
        f -= f[:128].mean(0)
        y = (rankdata(r[:,5:],axis=0)-.5)/128-.5
        observed = np.zeros((128,3,11))
        observed[:,0,5:] = y-start[:128,5:]
        observed[:,1,5:] = r[:,5:]>0
        observed[:,2,5:] = abs(y)
        t = observed.reshape(128,33)
        gram += f[:128].T@f[:128]
        rhs += f[:128].T@(t-t.mean(0))
        blocks.append((h,start,f,t))
    shared = np.linalg.solve(gram,rhs)
    predictions = []
    for h,start,f,t in blocks:
        fitted = f@shared
        a = f[:128]
        leverage = (np.linalg.solve(gram,a.T).T*a).sum(1,keepdims=True)
        fitted[:128] -= (t-t.mean(0)-fitted[:128])*leverage/(1-leverage)
        remaining = t-fitted[:128]
        remaining -= remaining.mean(0)
        context = np.c_[h,fitted]
        g = np.tanh(layer(layer(context,'personal.0',True),'personal.2'))
        g -= g[:128].mean(0)
        private = g[128:]@np.linalg.solve(6*np.eye(24)+g[:128].T@g[:128],g[:128].T@remaining)
        z = np.c_[context[128:],private,np.broadcast_to(t.mean(0),private.shape),
                  np.broadcast_to(abs(remaining).mean(0),private.shape)]
        final = start[128:]+fitted[128:,:11]+private[:,:11]+layer(layer(z,'decode.0',True),'decode.2')
        predictions.append(issue.net.twin.project(final[:,5:]))
    return np.vstack(predictions)


def precision(model,ref,queries,saved):
    """Isolate finite-precision drift from any failure to reproduce the actual forecast."""
    r = torch.as_tensor(ref,dtype=torch.float32)
    z,lengths = issue.visible(r,queries)
    np.testing.assert_array_equal(issue.predict(model,z,r,lengths),saved)
    independent = recover({k:v.numpy() for k,v in model.state_dict().items()},ref,queries)
    # Integer midrank division in features() uses PyTorch's default floating type.
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        z,lengths = issue.visible(r.double(),queries)
        double = issue.predict(copy.deepcopy(model).double(),z,r.double(),lengths)
    finally:
        torch.set_default_dtype(original)
    np.testing.assert_allclose(double,independent,rtol=0.,atol=1.e-10)
    return dict(single_gap=float(abs(independent-saved).max()),
                single_rms=float(np.mean((independent-saved)**2)**.5),
                double_gap=float(abs(independent-double).max()))


def verify(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    issue.net.frozen(root,'issue',LOCK)
    issue.net.frozen(root,'net',issue.NET)
    receipt = read(checked(root/'issued.json',pin))
    assert receipt['plan']==issue.net.PLAN and receipt['lock']==LOCK and receipt['names']==issue.NAMES
    profiles = read(checked(root/'profiles/issued.json',receipt['profiles']))
    assert profiles['names']==list(issue.VARIANTS)
    nets = issue.networks(root,profiles['fits'])
    sites = issue.bank.source.site_map()
    reports = {}
    for site,people in sites.items():
        ref,q,ids = issue.previous.inputs(people)
        name = site+'.npz'
        with np.load(checked(root/'profiles'/name,profiles['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],np.cumsum(list(map(len,q))))
            saved = f['seeds']
            np.testing.assert_array_equal(saved.mean(0),f['pred'])
        diagnostics = []
        for i,seed in enumerate(issue.net.SEEDS):
            group = {}
            for key,arm in zip(('full','fixed','clean','displaced'),('full','fixed','clean','full'),strict=True):
                model,trace = issue.adapt(nets[seed,arm],torch.tensor(ref,dtype=torch.float32),seed,key=='displaced')
                name = f'{site}_{seed}_{key}.npz'
                with np.load(checked(root/'profiles'/name,profiles['files'][name])) as f:
                    np.testing.assert_array_equal(trace,f['trace'])
                    for k,v in model.state_dict().items():
                        np.testing.assert_array_equal(v.numpy(),f[k])
                group[key] = model
            ordered = [group['full'],group['fixed'],group['clean'],nets[seed,'full'],
                       group['displaced'],nets[seed,'fixed'],nets[seed,'clean']]
            diagnostics.extend(precision(m,ref,q,p) for m,p in zip(ordered,saved[i],strict=True))
        peaks = {key:max(d[key] for d in diagnostics) for key in diagnostics[0]}
        reports[site] = dict(cells=len(ids),people=len(people),refits=8,exact=len(diagnostics),
                             within_original_limit=peaks['single_gap']<2.e-5,**peaks)
        print(site,peaks,flush=True)
    reader = issue.bank.base.reader()
    for i,pair_pin in enumerate(receipt['pairs']):
        path = root/str(i)
        proof = read(checked(path/'issued.json',pair_pin))
        # Independently regenerate the historical features instead of reading 1044 arrays.
        pair,allowed,expected,rows = earlier.issue.rows(root,profiles,i)
        assert proof['pair']==pair and proof['allowed']==allowed
        records = []
        for j,site in enumerate(allowed):
            group = []
            for key,_,a,b,p in rows(site):
                target = issue.bank.base.targets(reader,allowed,site,key)
                group.append((a,b,p,a-target))
            np.testing.assert_allclose(np.mean([np.mean(e**2) for *_,e in group]),expected[j],atol=2.e-13,rtol=0.)
            records.append(group)
        w = earlier.refit(records)
        del records,group
        with np.load(checked(path/'fit.npz',proof['files']['fit.npz'])) as f:
            fit_gap = float(abs(w-f['weights']).max())
            assert fit_gap<2.e-10
        for site in pair:
            ids,blocks = [],[]
            for _,keys,a,b,p in rows(site):
                values = [issue.net.twin.project(arr) for arr in earlier.correction(a,b,p,w)]
                ids.append(keys)
                blocks.append(np.concatenate([np.stack(values),p[:3]]))
            name = site+'.npz'
            with np.load(checked(path/name,proof['files'][name])) as f:
                np.testing.assert_array_equal(f['ids'],np.concatenate(ids))
                gap = float(abs(f['pred']-np.concatenate(blocks,1)).max())
            assert gap<1.e-11
            reports[site].update(calibration=gap,fit=fit_gap)
    assert len(reports)==6 and all('calibration' in r for r in reports.values())
    print(write(root/'replay.json',dict(study=1048,issue=pin,sites=reports)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]),sys.argv[2])
