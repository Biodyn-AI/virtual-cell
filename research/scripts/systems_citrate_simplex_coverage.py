"""1029 post hoc coverage and absolute calibration gaps from signed summaries only."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_citrate_simplex_proper as model
from scripts.systems_citrate_joint_parent import require,digest,REPO

PIN='5c6ea13d142aeee2c5da76e52f41b8c97e06b34972a0b425ce287652254bd735'
PLAN='d7e60485175c465b81ba8ad69b65a73045b800ffaf2eb7dd71b45cc883280c0f'


def recover(entry):
    omissions=np.asarray(entry['omissions'])
    n=len(omissions)
    return n*entry['point']-(n-1)*omissions


def contrast(level,trial,rival):
    return 100*(trial-rival),100*(np.abs(rival-level)-np.abs(trial-level))


def panel(scores):
    old=model.old
    n=scores['people']
    W,freq=old.sampling.schedule(n)
    def report(z):
        intervals={str(k):old.intervals(z[n+1:n+1+k],None) for k in old.sampling.DRAWS}
        if len(freq):
            intervals['exact']=old.intervals(z[-len(freq):],freq)
        return dict(point=z[0],omissions=z[1:n+1].tolist(),intervals=intervals)
    out={}
    for pct in (50,80,95):
        level=pct/100.
        baseline=scores['metrics']['coverage'+str(pct)]
        rates=W@np.stack([recover(baseline[k]) for k in model.METHODS],axis=1)
        require(rates.min()>=-1.e-11 and rates.max()<=1.+1.e-11,'Invalid recovered rate')
        for k,r in zip(model.METHODS,rates.T,strict=True):
            original=baseline[k]
            replica=report(r)
            np.testing.assert_allclose(r[:n+1],[original['point'],*original['omissions']],atol=1.e-11,rtol=0.)
            for tag,bound in replica['intervals'].items():
                np.testing.assert_allclose(list(bound.values()),list(original['intervals'][tag].values()),
                                           atol=1.e-11,rtol=0.)
        trial=rates[:,-1]
        delta,gains={},{}
        for j,k in enumerate(model.METHODS[:-1]):
            difference,improvement=contrast(level,trial,rates[:,j])
            delta[k],gains[k]=report(difference),report(improvement)
        for k,idx in [('all',slice(0,14)),('previous',slice(0,7)),('controls',slice(7,14))]:
            gap=np.abs(rates[:,idx]-level)
            gains[k]=dict(**report(100.*(gap.min(1)-abs(trial-level))),
                          winner=model.METHODS[idx][gap[0].argmin()])
        out[str(pct)]=dict(delta=delta,gains=gains)
    return out


def run(root):
    require(digest(REPO/'docs/systems_citrate_simplex_coverage_plan.md')==PLAN,'Unknown plan')
    signed=model.m.sets.record(root/'proper.json',PIN)
    sites={key:panel(vals) for key,vals in signed['sites'].items()}
    output=root/'coverage.json'
    with output.open('x') as out:
        json.dump(dict(post_hoc=True,proper=PIN,plan=PLAN,code=digest(Path(__file__)),sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(output))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
