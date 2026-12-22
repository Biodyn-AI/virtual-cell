"""Issue all masked-transfer forecasts before opening the historical scoring files."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch
from scripts.protein1076_net import graph,bank,net,ARMS,STEPS,PLAN,read,write,checked

LOCK = 'd21f3f1f4b987e49df20ed135566b4352d5a891896259fbf44a9efaa995dc80a'
NAMES = ['partial1076']+['partial1076/'+k for k in ('old','cite','displaced','unadapted','no_graph',
                                                    'direct','direct_old','direct_cite','direct_displaced')]


def design(a,b,p,q,direct):
    ranks = .5*(rankdata(q,axis=0)-.5)/len(a)
    adapted = p[:3].mean(0)
    basic = np.stack([adapted-a,adapted-b,adapted-p[[3,5,6]].mean(0)],2)
    transition = graph.transition(np.column_stack([ranks,a]))
    full = graph.walks(transition,a,basic)
    v = (direct-adapted).transpose(1,0,2).reshape(len(a),30)
    steps = [v]
    for j in range(1,5):
        v = transition@v
        if j in (1,4):
            steps.append(v)
    extra = np.stack(steps,2).reshape(len(a),5,6,3)
    extra -= extra.mean(0)
    designs = [np.concatenate([full,extra[:,j]],axis=2) for j in range(5)]
    plain = designs[0].copy()
    plain[:,:,3:18] = 0.
    plain[:,:,19:] = 0.
    return [*designs,plain]


def solve(stats):
    assert stats.shape==(4,6,22,22)
    scale = stats[:,:,0,0].sum(1)
    assert np.min(scale)>0
    normal = np.mean(stats/scale[:,None,None,None],0)
    gram,rhs = normal[:,1:,1:],normal[:,1:,0]
    lam = np.diag([.002]*3+[.01]*15+[.002,.01,.01])
    shrink = np.linalg.solve(gram+2*lam,gram)
    residual = np.linalg.solve(gram+2*lam,rhs[:,:,None])[:,:,0]
    common = np.linalg.solve((gram-gram@shrink).sum(0)+lam,
                             (rhs-(gram@residual[:,:,None])[:,:,0]).sum(0))
    return common+residual-shrink@common


def networks(root,training):
    nets = {}
    for seed in net.SEEDS:
        name = f'trace{seed}.npz'
        with np.load(checked(root/name,training['files'][name])) as f:
            assert f['trace'].shape==(STEPS,4,3) and np.isfinite(f['trace']).all()
            assert np.any(f['masks']==0) and np.any(f['masks']==2)
        for arm in ARMS:
            name = f'{seed}_{arm}.npz'
            model = net.Recover().eval()
            with np.load(checked(root/name,training['files'][name])) as f:
                model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
            nets[seed,arm] = model
    return nets


def prepare(root,sites,trained):
    parent = read(checked(graph.base.ROOT/'issued.json',graph.base.PARENT))
    previous = read(checked(graph.base.ROOT/'profiles/issued.json',parent['profiles']))
    profiles = root/'profiles'
    profiles.mkdir()
    nets = networks(root,trained)
    files = {}
    for site,people in sites.items():
        ref,queries,ids = graph.old.previous.inputs(people)
        ref = torch.as_tensor(ref,dtype=torch.float32)
        z,lengths = graph.old.visible(ref,queries)
        forecasts,losses = [],[]
        for seed in net.SEEDS:
            group,training = [],[]
            for arm in ARMS:
                adapted,trace = graph.old.adapt(nets[seed,arm],ref,seed,False)
                group.append(graph.old.predict(adapted,z,ref,lengths))
                training.append(trace)
            group.append(graph.old.predict(nets[seed,'all'],z,ref,lengths))
            losses.append(np.stack(training))
            forecasts.append(np.stack(group))
        name = site+'.npz'
        ends = np.cumsum(lengths.numpy())
        with np.load(checked(graph.base.ROOT/'profiles'/name,previous['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
        files[name] = bank.save(profiles/name,ends=ends,ids=ids,q=np.vstack(queries),
                                seeds=np.stack(forecasts),trace=np.stack(losses))
        print('Adapted',site,len(ids),flush=True)
    return files


def issue(root,trained,lock):
    assert __debug__ and torch.get_num_threads()==1
    net.frozen(root,'net',LOCK)
    net.frozen(root,'issue',lock)
    training = read(checked(root/'trained.json',trained))
    assert training['plan']==PLAN and training['lock']==LOCK and training['steps']==STEPS
    sites = bank.source.site_map()
    profiles = prepare(root,sites,training)
    reader = bank.base.reader()
    files,folds = {},[]
    for i in range(3):
        pair,allowed,expected,blocks = graph.base.profiles(sites,i)
        stats = np.zeros((6,4,6,22,22))
        for j,site in enumerate([*allowed,*pair]):
            name = site+'.npz'
            with np.load(checked(root/'profiles'/name,profiles[name])) as f:
                ends,ids,q,direct = f['ends'],f['ids'],f['q'],f['seeds'].mean(0)
            predictions = []
            lo = 0
            for (key,a,b,p),hi in zip(blocks(site),ends,strict=True):
                values = direct[:,lo:hi]
                x = design(a,b,p,q[lo:hi],values)
                if site in allowed:
                    y = bank.base.targets(reader,allowed,site,key)-a
                    for k,u in enumerate(x):
                        stats[k,j] += graph.base.moments(u,y)/len(sites[site])
                else:
                    calibrated = [net.twin.project(a+np.einsum('nmd,md->nm',u,w))
                                  for u,w in zip(x,weights,strict=True)]
                    predictions.append(np.stack([*calibrated,*values[:4]]))
                lo = hi
            if j==3:
                np.testing.assert_allclose(stats[:,:,:,0,0].sum(2),np.tile(expected,(6,1)),atol=2.e-13,rtol=0.)
                weights = np.stack([solve(s) for s in stats])
                fit = f'fit{i}.npz'
                files[fit] = bank.save(root/fit,stats=stats,weights=weights)
            if site in pair:
                files[name] = bank.save(root/name,ends=ends,ids=ids,pred=np.concatenate(predictions,1))
                print('Issued',site,len(ids),flush=True)
        folds.append(dict(pair=pair,allowed=allowed))
    net.frozen(root,'issue',lock)
    print(write(root/'issued.json',dict(study=1076,plan=PLAN,lock=lock,training=trained,profiles=profiles,
                                        files=files,folds=folds,names=NAMES)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    issue(Path(sys.argv[1]),*sys.argv[2:])
