"""896 numerical addendum. Complete the same strictly convex stationarity equation."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from scipy.optimize import minimize,root,OptimizeResult
import torch
from scripts import systems_division_calibration as a
from scripts import systems_division_renewal as b


def solve(objective,x,**kwargs):
    fit=minimize(objective,x,**kwargs)
    grad=np.abs(fit.jac).max()
    print("Initial",fit.success,fit.message,"max gradient",grad,flush=True)
    if fit.success and grad<.005:
        fit.fallback=False
        return fit
    start=fit.x if np.isfinite(fit.x).all() else x
    def gradient(at):
        return objective(at)[1]
    for method,options in [("krylov",dict(fatol=.0002,maxiter=8,line_search=None)),
                           ("hybr",dict(xtol=1.e-9,eps=1.e-12))]:
        outcome=root(gradient,start,method=method,options=options)
        value,g=objective(outcome.x)
        print("Root",method,outcome.success,outcome.message,"max gradient",np.abs(g).max(),flush=True)
        if outcome.success and np.isfinite(value) and np.abs(g).max()<.005:
            return OptimizeResult(x=outcome.x,fun=value,jac=g,nit=fit.nit+int(getattr(outcome,"nit",0)),
                                  success=True,fallback=True)
    raise ArithmeticError("Stationarity was not established")


def issue(pin,extra):
    a.freeze(pin)
    for rel,sha in b.manifest(a.HOME/"solver.sha256",extra).items():
        stored=b.checked(a.HOME/rel,sha)
        folder="tests" if stored.name.startswith("test_") else ("docs" if stored.suffix==".md" else "scripts")
        b.checked(Path(folder)/stored.name,sha)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=a.HOME/"issued"
    assert folder.is_dir() and not (folder/"issued.json").exists()
    details={}
    original=a.minimize
    try:
        # Keep feature construction, gradients, caps and checks in the locked module.
        a.minimize=solve
        for site in b.SITES:
            print("Reconstruct pilot",site,flush=True)
            query,pilot,report,records=a.fit(site)
            file=folder/(site+".npz")
            audit=folder/(site+"_forward.npz")
            for path,contents in ((file,query),(audit,pilot)):
                if path.exists():
                    stored=b.load(path)
                    assert set(stored)==set(contents)
                    for key,value in contents.items():
                        np.testing.assert_array_equal(stored[key],value)
                    print("Reproduced",path.name,flush=True)
                else:
                    with path.open("xb") as stream:
                        np.savez(stream,**contents)
            labels=pilot["calibration"]
            details[site]=dict(file=b.digest(file),forward=b.digest(audit),fits=records,
                cutoffs=report,calibration=len(labels),events=int((labels>=2).sum()),query=len(query["key"]),
                peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            print("Issued",site,details[site]["file"],details[site]["peak_bytes"],flush=True)
            del query,pilot
    finally:
        a.minimize=original
    a.freeze(pin)
    receipt=folder/"issued.json"
    with receipt.open("x") as stream:
        print(json.dumps(dict(study=896,lock=pin,solver=extra,source=a.PRIOR,sites=details),
                         indent=2,allow_nan=False),file=stream)
    print("Release",b.digest(receipt),flush=True)


if __name__=="__main__":
    issue(*sys.argv[1:])
