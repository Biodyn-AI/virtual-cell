"""1078. Retrospective error on each original Merck matrix, before ALMANAC training."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1078_replay as replay
from scripts.growth1078_replay import fit
from scripts.growth1078_score import previous

ASSAYS = ['viability','relative_growth_rate']
ARMS = ['transfer','shuffled','independent']


def merge(x):
    y = np.zeros((len(x),4,4))
    for j in range(4):
        a,b = divmod(j,2)
        y[:,a:a+3,b:b+3] += x[:,j].reshape(-1,3,3)
    return y/np.outer([1,2,2,1],[1,2,2,1])


def direct(x):
    # Reconstruct each original well by indexing the covering subgrids.
    return np.stack([np.mean([x[:,2*i+j,3*(a-i)+b-j] for i in range(2) for j in range(2)
                              if 0<=a-i<3 and 0<=b-j<3],axis=0,dtype=float)
                     for a in range(4) for b in range(4)],1).reshape(-1,4,4)


def inputs(root):
    rec = json.loads(fit.checked(root/'source.json',fit.train.SOURCE).read_text())
    with np.load(fit.checked(root/'merck.npz',rec['output'])) as f:
        ids = f['groups']
        primary = ids[:,0]!='3'
        _,p = np.unique(ids[primary,2:],axis=0,return_inverse=True)
        keep = np.flatnonzero(primary)[p%5==0]
        ids = ids[keep]
        _,pairs = np.unique(ids[:,2:],axis=0,return_inverse=True)
        _,lines = np.unique(ids[:,1],return_inverse=True)
        assert np.unique(pairs).size==117 and len(ids)*4==18252
        return f['profiles'][keep],pairs,lines


def issue(root,pin):
    fit.lock(root,'source_check',pin)
    manifest = json.loads(fit.checked(root/'training.json',fit.TRAIN).read_text())
    fit.lock(root,'train',manifest['lock'])
    x,_,_ = inputs(root)
    forecasts = []
    for k in range(2):
        data = x[:,:,:6,k].reshape(-1,6)
        a,b = data[:,:3,None],data[:,None,3:]
        low = np.minimum(a,b)
        baseline = np.where(low<0,low,a.clip(max=1.)*b.clip(max=1.))
        offset = merge(baseline.reshape(-1,4,9))
        q = np.arcsinh((1.-data)/.25)
        models = []
        for arm in ARMS[:2]:
            grids = []
            for seed in fit.train.SEEDS:
                name = arm+str(seed)+'.npz'
                net = fit.train.fresh(seed)
                with np.load(fit.checked(root/'models'/name,manifest['files'][name])) as f:
                    net.load_state_dict({j:fit.torch.from_numpy(f['pre_'+j]) for j in net.state_dict()})
                pred = fit.train.predict(net,q,k)
                np.testing.assert_allclose(pred,replay.network(net,q,k),rtol=0.,atol=2.e-6)
                grids.append(pred.reshape(-1,4,9))
            full = merge(np.mean(grids,0,dtype=float))
            np.testing.assert_allclose(full,np.mean([direct(g) for g in grids],0),atol=1.e-12)
            models.append(offset+.15*np.sinh(full))
        forecasts.append([*models,offset])
    folder = root/'source_check'
    folder.mkdir()
    with (folder/'surfaces.npz').open('xb') as f:
        np.savez_compressed(f,values=np.array(forecasts))
    fit.write(folder/'issued.json',dict(study=1078,lock=pin,training=fit.TRAIN,arms=ARMS,
                                        assays=ASSAYS,digest=fit.digest(folder/'surfaces.npz')))


def resample(loss,pair,line,n):
    p,q = pair.max()+1,line.max()+1
    grid = np.zeros((p,q,loss.shape[1]))
    grid[pair,line] = loss
    mask = np.zeros((p,q))
    mask[pair,line] = 1.
    assert mask.sum()==len(loss)
    def estimate(a,b):
        # Reweight the pair's recorded lines, then average the supported pairs.
        mass = b@mask.T
        weight = a*(mass>0)
        valid = weight.sum(1)>0
        count = np.maximum(1,weight.sum(1))
        value = [(weight*((b@z.T)/np.maximum(1,mass))).sum(1)/count for z in np.moveaxis(grid,2,0)]
        return np.column_stack(value)[valid]
    a = np.ones((1+p+q,p))
    b = np.ones((1+p+q,q))
    a[1:1+p] -= np.eye(p)
    b[1+p:] -= np.eye(q)
    omissions = estimate(a,b)
    rng = np.random.default_rng(1078)
    draws = []
    for i in range(0,n,256):
        count = min(n-i,256)
        draws.append(estimate(rng.multinomial(p,[1/p]*p,count),rng.multinomial(q,[1/q]*q,count)))
    return omissions,np.vstack(draws)


def score(root,pin):
    folder = root/'source_check'
    issue = json.loads(fit.checked(folder/'issued.json',pin).read_text())
    fit.lock(root,'source_check',issue['lock'])
    data,pair,line = inputs(root)
    with np.load(fit.checked(folder/'surfaces.npz',issue['digest'])) as f:
        values = f['values']
    reports,arrays = {},{}
    for k,name in enumerate(ASSAYS):
        y = direct(data[:,:,6:,k])
        for i in range(4):
            a,b = divmod(i,2)
            np.testing.assert_allclose(y[:,a:a+3,b:b+3].reshape(-1,9),data[:,i,6:,k])
        loss = abs(values[k]-y).mean((2,3)).T
        base,draws = resample(loss,pair,line,32768)
        np.testing.assert_allclose(base[0],np.mean([loss[pair==j].mean(0) for j in np.unique(pair)],0))
        assert len(base)==1+np.unique(pair).size+np.unique(line).size
        arrays[name] = np.vstack([base,draws])
        reports[name] = dict(mae=dict(zip(ARMS,base[0],strict=True)),draws=len(draws),omissions=len(base)-1,
            margins={arm:previous.describe(arrays[name][:,j]-arrays[name][:,0],len(base))
                     for j,arm in enumerate(ARMS) if j})
    with (folder/'audit.npz').open('xb') as out:
        np.savez_compressed(out,pair=pair,line=line,**arrays)
    fit.write(folder/'summary.json',dict(study=1078,post_hoc=True,issue=pin,pairs=int(pair.max()+1),
              lines=int(line.max()+1),matrices=len(pair),reports=reports,digest=fit.digest(folder/'audit.npz')))


if __name__=='__main__':
    fit.torch.set_num_threads(1)
    {'issue':issue,'score':score}[sys.argv[1]](Path(sys.argv[2]),sys.argv[3])
