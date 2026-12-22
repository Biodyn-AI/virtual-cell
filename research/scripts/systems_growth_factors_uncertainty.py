"""921 post hoc bound on the value of downweighting uncertain adjustments."""
import json
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

from scripts.systems_growth_factors_limits import PIN


def bounds(r,d,uncertainty,v):
    """Primal and supporting-plane bounds. Include all zero-direction rows."""
    n=len(r)
    nonzero=d!=0.
    constant=v@abs(r)
    if nonzero.any():
        roots=-r[nonzero]/d[nonzero]
        mass=abs(d[nonzero])*v[nonzero]
        order=np.argsort(roots)
        shift=roots[order[np.searchsorted(np.cumsum(mass[order]),mass.sum()/2)]]
        constant=v@abs(r+d*np.clip(shift,0.,1.))
    levels,ix=np.unique(uncertainty,return_inverse=True)
    m=len(levels)
    design=sparse.csr_matrix((d,(np.arange(n),ix)),shape=(n,m))
    difference=sparse.diags([-1.,1.],[0,1],shape=(m-1,m))
    constraint=sparse.bmat([[design,-sparse.eye(n)],[-design,-sparse.eye(n)],[difference,None]],format='csr')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        fit=linprog(np.r_[np.zeros(m),n*v],constraint,np.r_[-r,r,np.zeros(m-1)],
                    bounds=[(0.,1.)]*m+[(0.,None)]*n,method='highs-ipm',
                    options={'threads':1,'parallel':False,'time_limit':45.})
    if not fit.success:
        raise RuntimeError(fit.message)
    feasible=np.minimum.accumulate(np.clip(fit.x[:m],0.,1.))
    upper=min(constant,v@abs(r+d*feasible[ix]))
    dual=fit.ineqlin.marginals/n
    z=np.clip(dual[n:2*n]-dual[:n],-v,v)
    lower=z@r+min(0.,np.cumsum(np.bincount(ix,weights=z*d)).min())
    assert lower<=upper+1.e-10 and lower-1.e-9<=fit.fun/n<=upper+1.e-9
    return dict(constant=constant,lower=lower-1.e-10,upper=upper+1.e-10,
                fixed=v@abs(r+.5*d),start=v@abs(r),movable=int(nonzero.sum()),levels=m)


def run():
    from scripts import systems_growth_factors_score as scorer
    receipt=scorer.OUT/'summary.json'
    assert __debug__ and scorer.base.digest(receipt)==PIN
    doc=json.loads(receipt.read_text())
    banks=scorer.load(doc['issued'])
    reader=scorer.base.release('nci_unmeasured_scored',doc['outcomes'],manifest='release.sha256')
    report={}
    for s,(rows,labels,p) in banks.items():
        with np.load(reader('held/'+s+'_outcomes.npz')) as z:
            np.testing.assert_equal(rows.center,z['ids'])
            y=z['values']
        with np.load(scorer.src.OUT/'issued'/(s+'_held.npz')) as z:
            np.testing.assert_equal(rows.center,z['ids'])
            uncertainty=z['features'][-1,:,6]
        v=1./rows.groupby('pair').pair.transform('size').to_numpy()/rows.pair.nunique()
        start=p[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
        delta=p[:,labels.index('visible921')]-p[:,labels.index('hidden921')]
        np.testing.assert_equal(delta[uncertainty==0],0.)
        np.testing.assert_equal(start+.5*delta,p[:,-1])
        row=bounds(start-y,delta,uncertainty,v)
        panel=doc['panels'][s+'_date']
        np.testing.assert_allclose(row['fixed'],panel['mae'],rtol=0.,atol=1.e-10)
        row['rival']=panel['groups']['all']['mae']
        report[s]=row
        print(s,row,flush=True)
    with (scorer.src.OUT/'uncertainty.json').open('x') as out:
        print(json.dumps(dict(study=921,post_hoc=True,scores=PIN,sites=report),
                         indent=2,allow_nan=False),file=out)


if __name__=='__main__':
    run()
