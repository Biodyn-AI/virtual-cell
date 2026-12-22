"""933 post hoc feasibility. One common simplex or one simplex per availability context."""
import json
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from scripts import systems_growth_factors_limits as earlier

PIN = '52cb8273d74e26c8d3f2bf1c6337f0b16c32eec224531a77bd0294bde3470b23'


def bracket(sites,split):
    """Primal and supporting-plane certificates, independent of solver tolerances."""
    m = sites[0][0].shape[1]
    groups = 2 if split else 1
    trial = np.full((groups,m),1./m)
    planes,targets = [],[]
    bundles = []
    for p,y,v,g,b in sites:
        group = g if split else np.zeros(len(y),int)
        assert np.isin(group,np.arange(groups)).all()
        assert p.shape==(len(v),m) and y.shape==v.shape==group.shape
        assert np.isfinite(p).all() and np.all(v>=0)
        blocks = []
        for j in range(groups):
            keep = group==j
            blocks.append((p[keep],y[keep],v[keep],p[keep]-y[keep,None],[]))
        bundles.append((blocks,b))
    equality = np.column_stack([np.repeat(np.eye(groups),m,axis=1),np.zeros(groups)])
    gap,lower,upper = 0.,-np.inf,np.inf
    for step in range(160):
        values = []
        for blocks,b in bundles:
            slopes = []
            loss = direct = -b
            for w,(p,y,v,r,signs) in zip(trial,blocks,strict=True):
                residual = r@w
                loss += v@abs(residual)
                direct += v@abs(p@w-y)
                signs.append(np.sign(residual))
                slopes.append((v*signs[-1])@r)
            gap = max(gap,abs(loss-direct))
            values.append(max(loss,direct))
            planes.append(np.concatenate(slopes))
            targets.append(b)
        upper = min(upper,max(values))
        inequalities = np.column_stack([planes,-np.ones(len(planes))])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
            fit = linprog(np.r_[np.zeros(groups*m),1.],inequalities,targets,
                          equality,np.ones(groups),bounds=[(0,None)]*(groups*m)+[(None,None)],
                          method='highs-ds',options={'threads':1,'parallel':False})
        if not fit.success:
            raise RuntimeError(fit.message)
        dual = earlier.normalize(-fit.ineqlin.marginals)
        slope = (dual@np.asarray(planes)).reshape(groups,m)
        intercept = -dual@np.asarray(targets)
        direct = np.zeros_like(slope)
        location = 0.
        for i,(blocks,b) in enumerate(bundles):
            mass = dual[i::len(sites)]
            location -= b*mass.sum()
            for h,(_,_,v,r,signs) in enumerate(blocks):
                direct[h] += r.T@(v*(mass@np.asarray(signs)))
        difference = np.max(abs(slope-direct))
        gap = max(gap,difference,abs(intercept-location))
        lower = max(lower,min(slope.min(1).sum()+intercept,direct.min(1).sum()+location))
        assert gap<1.e-10 and lower<=upper+1.e-10
        if upper-lower<.00001:
            break
        trial = np.stack([earlier.normalize(a) for a in fit.x[:-1].reshape(groups,m)])
    return dict(lower=lower-1.e-9,upper=upper+1.e-9,discrepancy=float(gap),rounds=step+1,
                methods=m,groups=groups,supporting_planes=len(planes))


def run():
    from scripts import systems_growth_contextual_score as scorer
    receipt = scorer.OUT/'summary.json'
    assert __debug__ and scorer.base.digest(receipt)==PIN
    doc = json.loads(receipt.read_text())
    banks = scorer.load(doc['issued'])
    reader = scorer.base.release('nci_unmeasured_scored',doc['outcomes'],manifest='release.sha256')
    assert banks['FF'][1]==banks['FG'][1] and len(banks['FF'][1])==309
    panels,sites = {},[]
    for s,(rows,labels,p) in banks.items():
        with np.load(reader('held/'+s+'_outcomes.npz')) as z:
            np.testing.assert_equal(rows.center,z['ids'])
            y = z['values']
        with np.load(scorer.src.OUT/'issued'/(s+'_held.npz')) as z:
            np.testing.assert_equal(rows.center,z['ids'])
            g = (z['count']>15).astype(int)
        v = 1./rows.groupby('pair').pair.transform('size').to_numpy()/rows.pair.nunique()
        comparison = doc['panels'][s+'_date']['groups']['all']
        b = comparison['mae']
        selected = [labels.index(k) for k in comparison['winner'].split('+')]
        np.testing.assert_allclose(v@abs(y-p[:,selected].mean(1)),b,rtol=0.,atol=1.e-11)
        panels[s] = dict(benchmark=b,counts=np.bincount(g).tolist(),mass=np.bincount(g,v).tolist())
        sites.append((p,y,v,g,b))
    out = {}
    keep = [not label.endswith('885') for label in labels]
    assert sum(keep)==300
    for key,bank in [('all',sites),('without885',[(p[:,keep],y,v,g,b) for p,y,v,g,b in sites])]:
        one = bracket(bank,False)
        two = bracket(bank,True)
        independent = earlier.bracket([(p-y[:,None],v,b) for p,y,v,g,b in bank])
        assert one['lower']<=independent['upper'] and independent['lower']<=one['upper']
        assert two['lower']<=one['upper']
        out[key] = dict(fixed=one,by_count=two,replay=independent)
        print(key,out[key],flush=True)
    with (scorer.src.OUT/'limits.json').open('x') as out_file:
        record = dict(study=933,post_hoc=True,scores=PIN,panels=panels,scenarios=out)
        print(json.dumps(record,allow_nan=False,indent=2),file=out_file)


if __name__=='__main__':
    run()
