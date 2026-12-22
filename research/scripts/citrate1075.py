"""Reconstruct paired 1072 person errors and resolve finite-draw uncertainty."""
import csv
import gzip
import hashlib
from itertools import combinations
import json
from math import factorial
from pathlib import Path
import numpy as np

PARENT = '45e56e322f8023eadfdad599dc394f871e77777912bf82d9678c26ce51271313'
EXACT = 'd478973a9f7ead2ff06386c9924173b1ca3cc4a8923c42cb7a3b0583e6612433'
CONTROL = [k+'1072' for k in ('no_reference','weights_only','fixed_delta','raw_distance',
                             'uniform','mean','no_chem','chem')]
OTHER = ['ridge','ridge_delta','rbf','rbf_delta','nearest','trees','trees_delta']
KEYS = CONTROL+['conventional','chemical_vs_nonchemical']
PROBS = np.array([.0125,.9875,.0125/3,1.-.0125/3])


def recover(point,drops):
    n = len(drops)
    x = n*point-(n-1)*drops
    assert (x>=-1.e-12).all()
    np.testing.assert_allclose(x.mean(0),point,atol=1.e-12,rtol=0.)
    return x


def exact(n):
    # Stars and bars enumerate multiplicities independently of 1072.
    bars = np.array([(-1,*b,2*n-1) for b in combinations(range(2*n-1),n-1)])
    k = np.diff(bars,axis=1)-1
    f = factorial(n)//np.prod(np.array([factorial(i) for i in range(n+1)])[k],axis=1)
    assert f.sum()==n**n
    return k/n,f


def quantiles(x,freq):
    order = np.argsort(x)
    return x[order[np.searchsorted(freq[order].cumsum(),PROBS*freq.sum())]]


def convolution(x,size):
    """Grid quantile envelopes with 1e-9 padding in cumulative probability."""
    n = len(x)
    step = np.ptp(x)/((size-1)//n)
    assert step>0.
    index = np.rint((x-x.min())/step).astype(int)
    assert n*index.max()<size
    law = np.bincount(index,minlength=size)/n
    prob = np.fft.irfft(np.fft.rfft(law)**n,n=size)
    assert abs(prob.sum()-1.)+abs(prob[prob<0].sum())<1.e-10
    cdf = np.cumsum(np.maximum(prob,0.))
    side = np.array([-1.,1.])
    location = np.searchsorted(cdf,PROBS[:,None]+side*1.e-9)
    return x.min()+step*(location/n+side*.5)


def contrasts(x,w,k):
    losses = w@x
    gains = losses[:,:-1]-losses[:,[-1]]
    return np.column_stack([gains[:,k:],gains[:,:k].min(1),gains[:,-2]-gains[:,-1]])


def checked(name,pin):
    file = Path('results/citrate1072_'+name)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==pin
    return file


def inputs():
    parent = json.loads(checked('assessment.json',PARENT).read_text())
    assert parent['decisions']['contribution']['keys']==CONTROL
    assert not parent['decisions']['contribution']['passes']
    tables = {}
    for key in ('points','omissions','summary'):
        with gzip.open(checked(key+'.csv.gz',parent[key+'_sha256']),'rt') as f:
            tables[key] = list(csv.DictReader(f))
            assert len(tables[key])==parent[key if key!='summary' else 'comparisons']
    return tables


def extract(site,n,tables):
    points = {r['method']:float(r['loss']) for r in tables['points'] if r['site']==site}
    drops = {(r['comparison'],int(r['omitted'])):r for r in tables['omissions'] if r['site']==site}
    names = OTHER+CONTROL
    full = np.array([points[k] for k in names+['calibrate1072']])
    omissions = []
    for i in range(n):
        rows = [drops[k,i] for k in names]
        assert len({r['loss'] for r in rows})==1
        omissions.append([float(r['best']) for r in rows]+[float(rows[0]['loss'])])
    return recover(full,np.array(omissions)),drops


def assess(site,n,tables):
    x,drops = extract(site,n,tables)
    raw = [r for r in tables['summary'] if r['site']==site and float(r['margin'])==0 and r['method']=='sample']
    original = {(r['comparison'],int(r['draws'])):r for r in raw}
    point = contrasts(x,np.ones((1,n))/n,len(OTHER))[0]
    omit = contrasts(x,(1.-np.eye(n))/(n-1),len(OTHER))
    rng = np.random.default_rng(286)
    length = 65536 if n==8 else 524288
    sampled = np.vstack([contrasts(x,rng.multinomial(n,np.full(n,1./n),4096)/n,len(OTHER))
                         for _ in range(length//4096)])
    rows = {}
    if n==8:
        w,freq = exact(n)
        assert len(w)==6435
        exhaustive = contrasts(x,w,len(OTHER))
        audit = json.loads(checked('exact.json',EXACT).read_text())
        assert audit['assessment']==PARENT and audit['draws']==sum(freq)
    errors = []
    for j,key in enumerate(KEYS):
        row = dict(gain=point[j],min_omission=omit[:,j].min(),nonpositive=int((omit[:,j]<=0).sum()))
        if key!=KEYS[-1]:
            errors.extend(abs(omit[:,j]-[float(drops[key,i]['gain']) for i in range(n)]))
        for size in (16384,65536,262144,524288):
            if size>length:
                continue
            q = np.quantile(sampled[:size,j],PROBS)
            row[str(size)] = q[:2].tolist()
            if key=='no_chem1072':
                row[str(size)+'_family'] = q[2:].tolist()
            if size<=65536 and key!=KEYS[-1]:
                ref = original[key,size]
                errors.extend(abs(np.r_[point[j],omit[:,j].min(),q[:2]]-
                                  [float(ref[k]) for k in ('gain','min_omit','lower975','upper975')]))
        if n==8:
            q = quantiles(exhaustive[:,j],freq)
            row['exact'] = q[:2].tolist()
            if key in CONTROL:
                errors.extend(abs(q[:2]-audit['results'][key]['absolute'][2:4]))
            if key=='no_chem1072':
                row['exact_family'] = q[2:].tolist()
        rows[key] = row
    assert max(errors)<1.e-12
    # Fixed control only. The reselected conventional field is nonlinear.
    delta = x[:,-3]-x[:,-1]
    coarse,fine = [convolution(delta,2**p) for p in (17,21)]
    assert (np.maximum(coarse[:,0],fine[:,0])<=np.minimum(coarse[:,1],fine[:,1])).all()
    if n==8:
        exact_q = quantiles(w@delta,freq)
        assert ((fine[:,0]<=exact_q)&(exact_q<=fine[:,1])).all()
    print(site,max(errors),fine,flush=True)
    return dict(people=n,max_replay_error=max(errors),contrasts=rows,
                no_chem_coarse=coarse.tolist(),no_chem_fine=fine.tolist())


def main():
    assert __debug__
    tables = inputs()
    panels = {site:assess(site,n,tables) for site,n in [('Michigan',8),('Texas',56),('Kidney',39)]}
    payload = dict(study=1075,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   assessment=PARENT,exact=EXACT,probabilities=PROBS.tolist(),panels=panels)
    with Path('results/citrate1075.json').open('x') as out:
        json.dump(payload,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
