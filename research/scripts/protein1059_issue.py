"""1059. Cross-marker context for locally adapted predictions, with held site pairs."""
from pathlib import Path
import sys
import numpy as np
from scripts import protein1048_issue as old
from scripts.protein1048_issue import bank,checked,check,read,write

ROOT = old.PARENT.parent/'2026-12-21-protein-1048'
PARENT = '831d43537631de49a3acfc3431b7f0575d47d14e5cb3bbe129482976a6172238'
PLAN = '8682fbb26adb85c0f7eb210b7f4a069cc0a289d631e2c159b851cc605b340b97'
NAMES = ['context1059']+['context1059/'+s for s in ('self','basic','no_update','shared','individual',
                                                       'strong','weak','fixed','shuffled')]


def peers(a):
    squares = a*a
    return np.sqrt(np.maximum(0.,(squares.sum(1,keepdims=True)-squares)/5.))


def design(anchor,shift,p,variant):
    after = p[:3]
    before = p[[3,5,6]]
    main,base = (after[1],before[1]) if variant==8 else (after.mean(0),before.mean(0))
    update = main-base
    x = np.stack([main-anchor,main-shift,update],axis=-1)
    if variant==3:
        x[:,:,2] = 0.
    size = np.sqrt((update*update).mean(0))
    context = np.stack([4*(anchor-.5),6*peers(anchor-.5)-1,16*peers(main-anchor)-1,
                        32*after.std(0)-1,np.broadcast_to(np.log(np.maximum(size,1.e-12)/.02),main.shape)],2)
    if variant==1:
        context[:,:,1:3] = 0.
    if variant==2:
        context.fill(0.)
    if variant==9:
        context = np.roll(context,1,axis=0)
    cross = context.clip(-2,2)[:,:,:,None]*x[:,:,None,:]
    wide = np.concatenate([x,cross.reshape(len(x),6,15)],axis=2)
    return wide-wide.mean(0)


def moments(x,y):
    block = np.concatenate([y[:,:,None],x],2).transpose(1,0,2)
    return block.transpose(0,2,1)@block/y.size


def solve(stats,variant):
    """Eliminate marker deviations from the shared-coefficient normal equations."""
    check(stats.shape==(4,6,19,19),'Missing training sites')
    mse = stats[:,:,0,0].sum(1)
    check((mse>0).all(),'Degenerate anchor')
    normal = (stats/mse[:,None,None,None]).mean(0)
    gram,rhs = normal[:,1:,1:],normal[:,1:,0]
    lam = np.diag([.002]*3+[.01]*15)*{6:5.,7:.2}.get(variant,1.)
    specific = gram+2.*lam
    if variant==4:
        common = np.linalg.solve(gram.sum(0)+lam,rhs.sum(0))
        return np.tile(common,(6,1))
    if variant==5:
        return np.linalg.solve(specific,rhs[:,:,None])[:,:,0]
    shrink = np.linalg.solve(specific,gram)
    residual = np.linalg.solve(specific,rhs[:,:,None])[:,:,0]
    common = np.linalg.solve((gram-gram@shrink).sum(0)+lam,
                             (rhs-(gram@residual[:,:,None])[:,:,0]).sum(0))
    return common+residual-shrink@common


def profiles(sites,i):
    a = read(checked(ROOT/'issued.json',PARENT))
    p = read(checked(ROOT/'profiles/issued.json',a['profiles']))
    b = read(checked(old.PARENT/'issued.json',old.ISSUE))
    folder = old.PARENT/str(i)
    record = read(checked(folder/'issued.json',b['pairs'][i]))
    pair,allowed = record['pair'],record['allowed']
    check(pair==list(bank.base.PAIRS[i]) and set(allowed)==set(sites)-set(pair),'Exclusion')
    check(a['parent']==old.ISSUE and list(old.VARIANTS)==p['names'],'Source')
    with np.load(checked(folder/'fit.npz',record['files']['fit.npz'])) as f:
        expected = f['grams'][:,0,0,0]
    def blocks(site):
        name = site+'.npz'
        previous = checked(folder/name,record['files'][name])
        profile = checked(ROOT/'profiles'/name,p['files'][name])
        return old.records(profile,previous,sites[site])
    return pair,allowed,expected,blocks


def issue(root,pin):
    check(__debug__,'Require assertions')
    checked(Path('docs/protein1059_plan.md'),PLAN)
    old.net.frozen(root,'issue',pin)
    reader = bank.base.reader()
    sites = bank.source.site_map()
    files,folds = {},[]
    for i in range(3):
        pair,allowed,expected,blocks = profiles(sites,i)
        stats = np.zeros((10,4,6,19,19))
        for j,site in enumerate(allowed):
            for key,a,b,p in blocks(site):
                y = bank.base.targets(reader,allowed,site,key)-a
                for k in range(10):
                    stats[k,j] += moments(design(a,b,p,k),y)/len(sites[site])
        np.testing.assert_allclose(stats[:,:,:,0,0].sum(2),np.tile(expected,(10,1)),atol=2.e-13,rtol=0.)
        weights = np.stack([solve(z,k) for k,z in enumerate(stats)])
        name = f'fit{i}.npz'
        files[name] = bank.save(root/name,stats=stats,weights=weights)
        folds.append(dict(pair=pair,allowed=allowed))
        for site in pair:
            forecasts = []
            for _,a,b,p in blocks(site):
                pred = [a+np.einsum('nmd,md->nm',design(a,b,p,k),w) for k,w in enumerate(weights)]
                forecasts.append(np.stack([old.net.twin.project(z) for z in pred]))
            name = site+'.npz'
            with np.load(ROOT/'profiles'/name) as f:
                files[name] = bank.save(root/name,ends=f['ends'],ids=f['ids'],pred=np.concatenate(forecasts,1))
            print(site,len(forecasts),flush=True)
    old.net.frozen(root,'issue',pin)
    print(write(root/'issued.json',dict(study=1059,parent=PARENT,plan=PLAN,lock=pin,files=files,
                                         folds=folds,names=NAMES)),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
