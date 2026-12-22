"""Descriptive only. Could any scalar multiple of a fixed change recover the lost accuracy?"""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scripts import five_expected_rank_run as prior


def coefficients(base,quarter,half,three_quarters,final):
    a = 2*(base+final-2*half)
    b = final-base-a
    for value,t in [(quarter,.25),(three_quarters,.75)]:
        other = ((1-t)*base+t*final-value)/(t*(1-t))
        np.testing.assert_allclose(other,a,rtol=0.,atol=2.e-14)
        np.testing.assert_allclose(value,base+t*(b+t*a),rtol=0.,atol=2.e-14)
    return np.column_stack((base,b,a))


def optimum(terms):
    c,b,a = terms.T
    assert a.min()>1.e-14
    t = -.5*b/a
    s = t.clip(0.,1.)
    return t,c-.25*b*b/a,c+s*(b+s*a)


def measures(terms,reference):
    optimum_step,unrestricted,segment = optimum(terms)
    assert np.all(unrestricted<=segment+1.e-13)
    assert np.all(segment<=np.minimum(terms[:,0],terms.sum(1))+1.e-13)
    def gain(x):
        return 100*(1.-x/reference)
    return dict(derivative=terms[:,1],curvature=terms[:,2],step=optimum_step,
                segment_error=segment,line_error=unrestricted,
                segment_pct=gain(segment),line_pct=gain(unrestricted),endpoint_pct=gain(terms.sum(1)))


def limits(x):
    return {str(k):np.percentile(x,[(100-k)/2,(100+k)/2]).tolist() for k in (95,97.5,99.375)}


def analyze(root,score):
    assert __debug__
    folder = root/'scores'
    record = json.loads(gzip.decompress(prior.checked(folder/'summary.json.gz',score).read_bytes()))
    assert record['study']==973 and record['methods'][293]=='crossfit973'
    methods = record['methods']
    _,spec = prior.model.field(methods)
    active = np.where(spec[:,1]<293)[0]
    assert len(active)==128627
    rescan = prior.load_module(prior.BASE/'2026-12-19-systems-protein-repeatability'/'fast.py',prior.FAST).rescan
    all_sites = {}
    for i,site in enumerate(prior.SITES):
        path = site+'.npy'
        panel = np.load(prior.checked(folder/path,record['files'][path]))
        rivals = panel[:,active]
        n = len(panel)
        omit = (1.-np.eye(n))/(n-1)
        draws = {}
        for count in (16384,65536):
            weights = np.random.default_rng([866,i,count]).multinomial(n,[1/n]*n,count)/n
            best = rescan(np.column_stack([rivals,np.zeros(n)]),weights)
            draws[str(count)] = (weights,best)
        earlier = record['sites'][site]['previous']
        all_sites[site] = {}
        for key in ('adaptive_joint','transplant972','crossfit973/no_residual'):
            j = methods.index(key)
            def mixture(t):
                if t==0. or t==1.:
                    return panel[:,293 if t else j]
                low,high = sorted([j,293])
                weight = 1-t if low==j else t
                match = np.where((spec==[low,high,weight]).all(1))[0]
                assert len(match)==1
                return panel[:,match[0]]
            terms = coefficients(*(mixture(t) for t in (0.,.25,.5,.75,1.)))
            point = measures(terms.mean(0,keepdims=True),rivals.mean(0).min())
            deleted = measures(omit@terms,(omit@rivals).min(1))
            intervals = {}
            for num,(sample,reference) in draws.items():
                intervals[num] = {k:limits(v) for k,v in measures(sample@terms,reference).items()}
                for level,bounds in intervals[num]['endpoint_pct'].items():
                    np.testing.assert_allclose(bounds,earlier['intervals'][num][level],atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(deleted['endpoint_pct'],earlier['omissions'],atol=1.e-10,rtol=0.)
            assert abs(point['endpoint_pct'][0]-earlier['percent'])<1.e-10
            all_sites[site][key] = dict(point={k:float(v[0]) for k,v in point.items()},
                                       omissions={k:v.tolist() for k,v in deleted.items()},intervals=intervals)
        print(site,[round(r['point']['line_pct'],7) for r in all_sites[site].values()],flush=True)
    print(prior.write(root/'direction.json',dict(study=973,score=score,post_hoc=True,sites=all_sites)))


if __name__=='__main__':
    analyze(Path(sys.argv[1]),sys.argv[2])
