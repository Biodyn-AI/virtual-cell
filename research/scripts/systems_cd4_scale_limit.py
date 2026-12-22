"""948. Best possible per-participant mixing in two prespecified CD4 families."""
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np

from scripts.systems_cd4_scale_score import assess,inputs,prior,SITES


PLAN = '24677b4e238db3f648a61d9f99c087a7fae52354b5991dc6ce3eec8bdb090bce'
SCORED = '7e1f0ded782d1384ac2027320cc51082316d05dc717b15e028778d087f0fbe55'
NAMES = ['precision942','scale943','reconcile947','distribution930/full','precision941/full','scale943/raw']
WIDTHS = (3,6)


def best(q):
    """Enumerate faces. A linear lower support certifies the optimum even under collinearity."""
    value = np.inf
    for size in range(1,len(q)+1):
        for subset in combinations(range(len(q)),size):
            sub = q[np.ix_(subset,subset)]
            # Impose sum(weights) = 1 with a Lagrange multiplier.
            kkt = np.ones((size+1,size+1))
            kkt[:-1,:-1] = sub
            kkt[-1,-1] = 0.
            coeff = np.linalg.lstsq(kkt,np.r_[np.zeros(size),1.],rcond=None)[0][:-1]
            if coeff.min() < -1.e-10:
                continue
            coeff = coeff.clip(0.)
            coeff /= coeff.sum()
            loss = coeff@sub@coeff
            if loss<value:
                value = loss
                w = np.zeros(len(q))
                w[list(subset)] = coeff
    return w,2.*min(q@w)-value-1.e-10,value


def check(q,w,lower,loss):
    """Independently verify using the second reconstruction and all vertex directions."""
    inputs.check(np.isfinite(q).all() and np.linalg.eigvalsh(q)[0]>=-1.e-13,'Invalid quadratic')
    inputs.check(min(w)>=0. and abs(w.sum()-1.)<1.e-12,'Invalid weights')
    value = (q*np.outer(w,w)).sum()
    tangent = value+2*((np.eye(len(w))-w)@q@w).min()
    inputs.check(abs(value-loss)<=1.e-13 and lower<=tangent-1.e-11 and
                 0.<=loss-lower<2.e-10,'Failed bound')


def comparisons(rivals,bounds,index,sizes=(16384,65536)):
    n = rivals.shape[1]
    bank = np.column_stack([rivals,bounds])
    labels = [str(i) for i in range(bank.shape[1])]
    groups = {j:(n+j,list(range(n))) for j in range(bounds.shape[1])}
    rows = assess(bank,labels,groups,index,sizes)
    return [dict(rows[j],winner=int(rows[j]['winner'])) for j in groups]


def diagnostics(panel,columns,pairs):
    n = len(columns)
    proof = {width:[] for width in WIDTHS}
    for scores in panel:
        singles = scores[columns]
        half = np.diag(singles)
        quarter = half.copy()
        for i,j in combinations(range(n),2):
            a,b = sorted([columns[i],columns[j]])
            def mixed(alpha):
                value = scores[pairs[a,b,alpha]]
                return (value-alpha**2*scores[a]-(1.-alpha)**2*scores[b])/(2*alpha*(1.-alpha))
            half[i,j] = half[j,i] = mixed(.5)
            quarter[i,j] = quarter[j,i] = mixed(.25)
            inputs.check(abs(mixed(.75)-mixed(.25))<1.e-13,'Other quarter')
        np.testing.assert_allclose(half,quarter,rtol=0.,atol=1.e-13)
        for width in WIDTHS:
            w,lo,v = best(half[:width,:width])
            check(quarter[:width,:width],w,lo,v)
            proof[width].append(dict(weights=w.tolist(),floor=lo,achieved=v))
        inputs.check(proof[6][-1]['achieved']<=proof[3][-1]['achieved']+1.e-13,'Nesting')
    return proof


def run(root):
    inputs.checked(inputs.REPO/'docs/systems_cd4_scale_limit_plan.md',PLAN)
    previous = root.parent/'2026-12-19-systems-cd4-reconcile/scores'
    with gzip.open(inputs.checked(previous/'comparisons.json.gz',SCORED)) as f:
        last = json.load(f)
    labels,spec = prior.combinations(last['methods'])
    inputs.check(labels==last['labels'] and len(labels)==68587,'Incomplete field')
    columns = [labels.index(k) for k in NAMES]
    pairs = {key:i for i,key in enumerate(spec)}
    sites = {}
    for index,site in enumerate(SITES):
        scores = np.load(inputs.checked(previous/(site+'.npy'),last['files'][site]))
        proof = diagnostics(scores,columns,pairs)
        bounds = np.column_stack([[item['floor'] for item in proof[k]] for k in WIDTHS])
        stats = comparisons(scores,bounds,index)
        for row in stats:
            row['winner'] = labels[row['winner']]
            limits = [q['family'] for q in row['limits'].values()]
            row['excluded'] = min(row['gain'],min(row['omissions']),*(v[0] for v in limits))<=0.
            row['adverse'] = any(v[1]<=0. for v in limits)
        sites[site] = dict(proofs=proof,comparisons=dict(zip(WIDTHS,stats,strict=True)))
        print(site,[(r['percent'],r['excluded']) for r in stats],flush=True)
    record = dict(study=948,plan=PLAN,code=inputs.sha(Path(__file__)),field=SCORED,
                  order=NAMES,allowance=1.e-10,sites=sites)
    print(inputs.write(root/'bounds.json',record),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
