"""Study 1020. Direction and size of four predeclared changes, from fixed losses."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts.five_expected_rank_run import checked,write,SITES
from scripts.systems_protein_ceiling_run import counts,DRAWS


DIRECT = 'marginals1020/direct_balanced'
PAIRS = dict(shift=('resampling971/shift',DIRECT),axis=('spectrum1013/direct_axis',DIRECT),
             calibrated=('orderflow991','marginals1020'),shape=('marginals1020/no_shape','marginals1020'))


def components(panel,names):
    n = len(names)
    pairs = n*(n-1)//2
    assert panel.shape[1]==n+3*pairs
    gaps = []
    def distance(a,b):
        i,j = sorted([names.index(a),names.index(b)])
        assert i<j
        k = n+i*(2*n-i-1)//2+j-i-1
        left,right = panel[:,i],panel[:,j]
        squared = 2*(left+right)-4*panel[:,k]
        for offset,p in [(1,.25),(2,.75)]:
            check = (p*left+(1-p)*right-panel[:,k+offset*pairs])/(p*(1-p))
            gaps.append(float(np.max(abs(check-squared))))
        assert squared.min()>-2.e-13 and max(gaps)<2.e-13
        return squared
    rows = {}
    for key,(a,b) in PAIRS.items():
        size = distance(a,b)
        gain = panel[:,names.index(a)]-panel[:,names.index(b)]
        rows[key] = np.column_stack([gain+size,size,gain])
    (a,b),(c,d) = PAIRS['shift'],PAIRS['calibrated']
    inner = (distance(a,d)+distance(b,c)-distance(a,c)-distance(b,d)).mean()/2
    product = rows['shift'][:,1].mean()*rows['calibrated'][:,1].mean()
    cosine = float(inner/np.sqrt(product)) if product>1.e-26 else None
    assert cosine is None or abs(cosine)<=1+1.e-10
    return rows,cosine,max(gaps)


def describe(matrix,draws):
    n = len(matrix)
    deleted = (matrix.sum(0)-matrix)/(n-1)
    limits = {k:np.quantile(c@matrix/n,[.0125,.9875],axis=0).tolist() for k,c in draws.items()}
    return dict(means=matrix.mean(0).tolist(),limits=limits,
                omissions=[deleted.min(0).tolist(),deleted.max(0).tolist()])


def diagnose(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = json.loads(gzip.decompress(checked(root/'scores/summary.json.gz',pin).read_bytes()))
    assert source['study']==1020 and list(source['sites'])==SITES
    records = {}
    for index,site in enumerate(SITES):
        name = site+'.npy'
        panel = np.load(checked(root/'scores'/name,source['files'][name]))
        values,cosine,gap = components(panel,source['methods'])
        draws = {d:counts(len(panel),index,d) for d in DRAWS}
        for key,(a,b) in PAIRS.items():
            label = 'direct/'+a if b==DIRECT else a
            row = source['sites'][site][label]
            assert abs(values[key][:,2].mean()-row['gain'])<1.e-13
            for d,c in draws.items():
                lohi = np.quantile(c@values[key][:,2]/len(panel),[.0125,.9875])
                np.testing.assert_allclose(lohi,row['absolute'][str(d)]['97.5'],rtol=0.,atol=2.e-13)
        records[site] = dict(cosine=cosine,check=gap,changes={k:describe(v,draws) for k,v in values.items()})
    return write(root/'direction.json',dict(study=1020,score=pin,sites=records,
                 columns=['direction','squared_size','gain'],pairs=PAIRS))


if __name__=='__main__':
    print(diagnose(Path(sys.argv[1]),sys.argv[2]))
