"""921 post hoc bound on the best possible common nonnegative average."""
import json
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

PIN='e4b45193b6d2bf788c5e060f5e7bc1870055869692d09468b4f0dc94bf9cbfed'


def normalize(values):
    w=np.maximum(0.,values)
    assert w.sum()>0 and np.isfinite(w).all()
    return w/w.sum()


def bracket(sites,direct=None):
    """Use only the simplex feasibility of the optimizer's suggestions."""
    m=sites[0][0].shape[1]
    proposal=np.full(m,1/m)
    forms,signs=[],[[] for _ in sites]
    lower,upper,errors=-np.inf,np.inf,0.
    for iteration in range(80):
        trial=[]
        for i,(r,v,b) in enumerate(sites):
            residual=r@proposal
            trial.append(v@abs(residual)-b)
            if direct is not None:
                forecasts,outcomes=direct[i]
                actual=v@abs(forecasts@proposal-outcomes)-b
                errors=max(errors,abs(actual-trial[-1]))
            sign=np.sign(residual)
            signs[i].append(sign)
            forms.append((v*sign)@r-b)
        upper=min(upper,max(trial))
        constraints=np.column_stack([forms,-np.ones(len(forms))])
        with warnings.catch_warnings():
            # SciPy forwards the HiGHS worker cap even where it is not listed.
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
            fit=linprog(np.r_[np.zeros(m),1.],constraints,np.zeros(len(forms)),
                        np.r_[np.ones(m),0.][None,:],[1.],bounds=[(0,None)]*m+[(None,None)],
                        method='highs-ds',options={'threads':1,'parallel':False})
        if not fit.success:
            raise RuntimeError(fit.message)
        dual=normalize(-fit.ineqlin.marginals)
        slope=dual@np.asarray(forms)
        # Independent check combining residual signs before multiplying the columns.
        check=np.zeros(m)
        for i,(r,v,b) in enumerate(sites):
            weights=dual[i::len(sites)]
            coefficient=np.asarray(signs[i]).T@weights
            check+=r.T@(coefficient*v)-b*weights.sum()
        errors=max(errors,abs(slope-check).max())
        lower=max(lower,min(slope.min(),check.min()))
        assert errors<1.e-10 and lower<=upper+1.e-10
        if upper-lower<.00001:
            break
        proposal=normalize(fit.x[:-1])
    return dict(lower=lower-1.e-10,upper=upper+1.e-10,discrepancy=errors,
                rounds=iteration+1,methods=m,supporting_planes=len(forms))


def run():
    from scripts import systems_growth_factors_score as scorer
    receipt=scorer.OUT/'summary.json'
    assert __debug__ and scorer.base.digest(receipt)==PIN
    doc=json.loads(receipt.read_text())
    banks=scorer.load(doc['issued'])
    reader=scorer.base.release('nci_unmeasured_scored',doc['outcomes'],manifest='release.sha256')
    sites,direct,baselines=[],[],{}
    assert banks['FF'][1]==banks['FG'][1] and len(banks['FF'][1])==300
    for s,(rows,labels,p) in banks.items():
        with np.load(reader('held/'+s+'_outcomes.npz')) as z:
            np.testing.assert_equal(rows.center,z['ids'])
            y=z['values']
        v=1./rows.groupby('pair').pair.transform('size').to_numpy()/rows.pair.nunique()
        prior=doc['panels'][s+'_date']['groups']['previous']
        b=prior['mae']
        selected=[labels.index(k) for k in prior['winner'].split('+')]
        np.testing.assert_allclose(v@abs(y-p[:,selected].mean(1)),b,rtol=0.,atol=1.e-11)
        baselines[s]=b
        sites.append((p-y[:,None],v,b))
        direct.append((p,y))
    record=bracket(sites,direct)
    record.update(study=921,post_hoc=True,scores=PIN,benchmarks=baselines)
    with (scorer.src.OUT/'limits.json').open('x') as out:
        print(json.dumps(record,allow_nan=False,indent=2),file=out)
    print(record)


if __name__=='__main__':
    run()
