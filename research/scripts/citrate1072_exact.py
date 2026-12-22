"""1072 post hoc sensitivity. Exact Michigan support for every fixed competitor."""
import csv
import gzip
from itertools import combinations
import json
from math import factorial
from pathlib import Path
import numpy as np
from scripts.citrate1072_verify import signed,schedule,interval

ISSUE='c4319acf629d6233df610612d595b513aec2236b2bef1a3c0801689bdd108a47'
SCORES='45e56e322f8023eadfdad599dc394f871e77777912bf82d9678c26ce51271313'
LEVELS=np.array([.025,.975,.0125,.9875,.003125,.996875])


def intervals(nominee,rival):
    n=len(nominee)
    # Choose n-1 dividers among n stars and n-1 separators.
    rows=np.array([np.diff((-1,*cuts,2*n-1))-1 for cuts in combinations(range(2*n-1),n-1)])
    weights=factorial(n)//np.prod(np.array([factorial(i) for i in range(n+1)])[rows],axis=1)
    assert weights.sum()==n**n and np.all(rows.sum(1)==n)
    reference=rows@rival/n
    assert min(reference)>0
    diff=rows@(rival-nominee)/n
    def quantile(v):
        indices=np.argsort(v)
        stop=np.cumsum(weights[indices])
        return v[indices[np.searchsorted(stop,np.ceil(LEVELS*n**n))]]
    return np.stack((quantile(diff),quantile(100*diff/reference)))


def run():
    assert __debug__
    root=Path('results')
    predictions=json.loads(signed(root/'citrate1072_issued.json',ISSUE).read_bytes())
    assessment=json.loads(signed(root/'citrate1072_assessment.json',SCORES).read_bytes())
    assert assessment['predictions']==ISSUE
    def table(name):
        p=signed(root/('citrate1072_'+name+'.csv.gz'),assessment[name+'_sha256'])
        with gzip.open(p,'rt') as f:
            return [r for r in csv.DictReader(f) if r['site']=='Michigan']
    checks={(r['comparison'],int(r['draws'])):r for r in table('summary') if float(r['margin'])==0}
    omitted={(r['comparison'],int(r['omitted'])):r for r in table('omissions')}
    w,mass=schedule(8)
    report={}
    for key in predictions['names'][:-1]:
        raw=checks[key,65536]
        assert int(raw['competitors'])==1
        # A fixed comparator's mean and omissions identify all eight donor losses.
        own,best=[8*float(raw[k])-7*np.array([float(omitted[key,i][h]) for i in range(8)])
                  for k,h in [('loss','loss'),('rival_loss','best')]]
        assert own.min()>=0 and best.min()>0
        actual=intervals(own,best)
        diff=w@best-w@own
        for j,metric in enumerate((diff,100*diff/(w@best))):
            np.testing.assert_allclose(actual[j],interval(metric[-len(mass):],mass),rtol=0.,atol=1.e-9)
            for size in (16384,65536):
                suffix='_pct' if j else ''
                targets=[float(checks[key,size][side+q+suffix]) for q in ('95','975','99375')
                         for side in ('lower','upper')]
                np.testing.assert_allclose(np.quantile(metric[9:9+size],LEVELS),targets,atol=1.e-9,rtol=0.)
        report[key]=dict(absolute=actual[0].tolist(),percentage=actual[1].tolist())
    with (root/'citrate1072_exact.json').open('x') as out:
        json.dump(dict(post_hoc=True,assessment=SCORES,site='Michigan',margin=0,levels=LEVELS.tolist(),
                       compositions=len(mass),draws=int(mass.sum()),results=report),out,indent=2,allow_nan=False)


if __name__=='__main__':
    run()
