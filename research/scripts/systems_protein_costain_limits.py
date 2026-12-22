"""Descriptive bounds for marker-wise weights, using only saved forecasts and losses."""
from itertools import combinations
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import five_expected_rank_run as prior


PAIRS = tuple(combinations(range(3),2))
PARENT = prior.BASE/'2026-12-19-systems-protein-crossfit'


def minimum(c,d):
    """Minimize the convex quadratic on the triangle and verify a supporting plane."""
    eye = np.eye(3)
    candidates = list(eye)
    for i,j in PAIRS:
        if d[i,j]>0:
            t = np.clip((d[i,j]+c[i]-c[j])/(2*d[i,j]),0.,1.)
            candidates.append((1-t)*eye[i]+t*eye[j])
    basis = eye[1:]-eye[0]
    hessian = -basis@d@basis.T
    assert np.linalg.eigvalsh(hessian)[0]>=-1.e-14
    delta = np.linalg.lstsq(hessian,basis@(d[:,0]-c),rcond=None)[0]
    inside = eye[0]+delta@basis
    if min(inside)>=0:
        candidates.append(inside)
    def objective(w):
        return w@c-.5*w@d@w
    w = min(candidates,key=objective)
    slope = c-d@w
    gap = max(0.,w@slope-slope.min())
    assert abs(w.sum()-1)<1.e-14 and min(w)>=0 and gap<1.e-11
    return w,objective(w),objective(w)-gap


def distances(records):
    d = np.zeros((3,3,6))
    for r in records:
        for i,j in PAIRS:
            d[i,j] += ((r[i]-r[j])**2).mean(0)
    return (d+d.transpose(1,0,2))/len(records)


def validate(d,loss,indices,count):
    gap = 0.
    for i,j in PAIRS:
        a,b = sorted((indices[i],indices[j]))
        mid = count+a*(2*count-a-1)//2+b-a-1
        check = 2*loss[a]+2*loss[b]-4*loss[mid]
        gap = max(gap,float(abs(check-d[i,j].mean())))
    assert gap<1.e-13
    return gap


def requested(path,receipt,key):
    name = key+'.npz'
    with np.load(prior.checked(path/name,receipt['files'][name])) as f:
        return f['ids'],f['pred']


def calculate(root,pin):
    prior.check(__debug__,'Use assertions')
    scores = json.loads(gzip.decompress(prior.checked(root/'scores/summary.json.gz',pin).read_bytes()))
    issue = prior.read(prior.checked(root/'issued.json',scores['issue']))
    earlier = prior.read(prior.checked(PARENT/'issued.json',issue['parent']))
    input_sites = prior.read(prior.checked(prior.BANK/'manifest.json',prior.MANIFEST))['sites']
    labels = ['costain983','crossfit973','costain983/no_stain']
    indices = [scores['methods'].index(k) for k in labels]
    out = {}
    for j,(site,people) in enumerate(input_sites.items()):
        fold = str(j//2)
        current = prior.read(prior.checked(root/fold/'issued.json',issue['pairs'][j//2]))
        old = prior.read(prior.checked(PARENT/fold/'issued.json',earlier['pairs'][j//2]))
        assert current['names'][0]==labels[0] and current['names'][4]==labels[2] and old['names'][0]==labels[1]
        records = []
        for key in people:
            ids,a = requested(root/fold,current,key)
            check,b = requested(PARENT/fold,old,key)
            np.testing.assert_array_equal(ids,check)
            records.append(np.stack([a[0],b[0],a[4]]))
        d = distances(records)
        name = site+'.npy'
        loss = np.load(prior.checked(root/'scores'/name,scores['files'][name])).mean(0)
        gap = validate(d,loss,indices,len(scores['methods']))
        markers = scores['markers'][site]
        c = np.stack([np.zeros(6),markers[labels[1]],markers[labels[2]]])
        np.testing.assert_allclose(c.mean(1),loss[indices]-loss[indices[0]],atol=2.e-13,rtol=0.)
        weights,values,bounds = zip(*(minimum(c[:,k],d[:,:,k]) for k in range(6)))
        baseline = scores['sites'][site]['previous']
        pct = lambda x: 100*(baseline['gain']-np.mean(x))/baseline['rival']
        out[site] = dict(weights=np.stack(weights).tolist(),improvement=(-np.array(values)).tolist(),
                         gain_pct=pct(values),upper_pct=pct(bounds),prior_pct=baseline['percent'],
                         max_gap=float(max(np.subtract(values,bounds))),distance_gap=gap)
    print(prior.write(root/'limits.json',dict(study=983,score=pin,methods=labels,sites=out)))


if __name__=='__main__':
    calculate(Path(sys.argv[1]),sys.argv[2])
