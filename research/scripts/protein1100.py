"""Cross-fit rank-dependent corrections from paired masked protein predictors."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1076_issue as prev
from scripts import protein1076_score as historical

NAMES = ['context','no_interactions','no_shrink','differences','old_only','shrink_only','simplex']
SOURCE = '2026-12-22-protein-1076'


def features(a, old, new):
    # Old and new have identical graph features but differ on the last three columns.
    shift = old[:,:,18:]
    changes = new[:,:,18:] - shift
    anchor = (a - a.mean(0))[:,:,None]
    views = {}
    for name in NAMES[:-1]:
        extra, penalty = [], []
        if name != 'shrink_only':
            extra.append(shift)
            penalty.extend([.002,.01,.01])
        if name not in ('old_only','shrink_only'):
            extra.append(changes)
            penalty.extend([.002,.01,.01])
        if name not in ('differences','no_shrink'):
            extra.append(.1*anchor)
            penalty.append(.002)
        if name not in ('no_interactions','differences'):
            z = np.concatenate(extra,axis=2)
            extra.extend([z*(4*anchor),z*(4*anchor)**2])
            penalty.extend([.01]*(2*z.shape[-1]))
        design = np.concatenate([old[:,:,:18],*extra],axis=2)
        views[name] = (design-design.mean(0),[.002]*3+[.01]*15+penalty)
    return views


def solve(stats, penalty):
    # Eliminate the marker-specific offsets from the joint ridge normal equations.
    scale = stats[:,:,0,0].sum(1)
    if np.min(scale)<=0 or not np.isfinite(stats).all():
        raise ValueError('Missing source signal')
    normal = np.mean(stats / scale[:,None,None,None],axis=0)
    gram, rhs = normal[:,1:,1:], normal[:,1:,0]
    lam = np.diag(penalty)
    shrink = np.linalg.solve(gram+2*lam,gram)
    residual = np.linalg.solve(gram+2*lam,rhs[:,:,None])[:,:,0]
    common = np.linalg.solve((gram-gram@shrink).sum(0)+lam,
                             (rhs-(gram@residual[:,:,None])[:,:,0]).sum(0))
    return common+residual-shrink@common


def simplex(moment):
    """Minimize the two network weights' residual quadratic on a closed triangle."""
    gram, rhs = moment[1:,1:],moment[1:,0]
    start = np.zeros(2)
    old,new = np.eye(2)
    choices = [start,old,new]
    interior = np.linalg.lstsq(gram,rhs,rcond=None)[0]
    if min(interior)>=0 and interior.sum()<=1:
        choices.append(interior)
    for x,y in [(start,old),(start,new),(old,new)]:
        d = y-x
        denom = d@gram@d
        if denom>0:
            choices.append(x+d*np.clip((d@(rhs-gram@x))/denom,0.,1.))
    return min(choices,key=lambda w: w@gram@w-2*w@rhs)


def issue(root):
    source = root.parent/SOURCE
    folder = root/'protein1100'
    folder.mkdir(exist_ok=True)
    proof = prev.read(prev.checked(source/'issued.json',historical.ISSUE))
    sites = prev.bank.source.site_map()
    reader = prev.bank.base.reader()
    files,folds = {},[]
    for i,fold in enumerate(proof['folds']):
        pair,allowed,expected,blocks = prev.graph.base.profiles(sites,i)
        assert fold == dict(pair=pair,allowed=allowed)
        if len(allowed)!=4 or set(allowed) & set(pair):
            raise ValueError('Require four source sites disjoint from the receiving pair')
        stats,penalties,weights = {},{},{}
        for j,site in enumerate([*allowed,*pair]):
            name = site+'.npz'
            with np.load(prev.checked(source/'profiles'/name,proof['profiles'][name])) as f:
                ends,ids,q,direct = f['ends'],f['ids'],f['q'],f['seeds'].mean(0)
            with np.load(prev.checked(source/name,proof['files'][name])) as f:
                np.testing.assert_array_equal(f['ids'],ids)
                np.testing.assert_array_equal(f['ends'],ends)
                np.testing.assert_array_equal(f['pred'][6:8],direct[:2])
            predictions = []
            lo = 0
            for (key,a,b,p),hi in zip(blocks(site),ends,strict=True):
                values = direct[:,lo:hi]
                new,old = prev.design(a,b,p,q[lo:hi],values)[:2]
                panel = features(a,old,new)
                panel['simplex'] = (np.stack([values[1]-a,values[0]-a],axis=2),[])
                if site in allowed:
                    y = prev.bank.base.targets(reader,allowed,site,key)-a
                    for k,(u,penalty) in panel.items():
                        moments = prev.graph.base.moments(u,y)
                        if k not in stats:
                            stats[k] = np.zeros((4,*moments.shape))
                            penalties[k] = penalty
                        stats[k][j] += moments/len(sites[site])
                else:
                    calibrated = []
                    for k,(u,_) in panel.items():
                        change = u@weights[k] if k=='simplex' else np.einsum('nmd,md->nm',u,weights[k])
                        calibrated.append(prev.net.twin.project(a+change))
                    predictions.append(np.stack(calibrated))
                lo = hi
            if j==len(allowed)-1:
                for k,s in stats.items():
                    np.testing.assert_allclose(s[:,:,0,0].sum(1),expected,atol=2e-13,rtol=0.)
                    weights[k] = simplex(s.sum((0,1))) if k=='simplex' else solve(s,penalties[k])
                fit = f'fit{i}.npz'
                files[fit] = prev.bank.save(folder/fit,**weights,**{'stats_'+k:v for k,v in stats.items()})
                folds.append(dict(fold,mixture=weights['simplex'].tolist()))
            if site in pair:
                files[name] = prev.bank.save(folder/name,ids=ids,ends=ends,pred=np.concatenate(predictions,axis=1))
                print('Issued',site,len(ids),file=sys.stderr,flush=True)
    return dict(source=historical.ISSUE,files=files,folds=folds,names=NAMES)


if __name__=='__main__':
    print(json.dumps(issue(Path(sys.argv[1])),indent=2,allow_nan=False))
